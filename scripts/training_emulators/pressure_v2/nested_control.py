"""Audit the exact kF limit of an extended emulator on the same fold."""
import argparse
import json
from pathlib import Path

import numpy as np

from grouped_gp import grouped_loss
from nested_pressure import COMMON, INPUTS, SETS, transform_target
from p1d_objective import nonlinear_objective


def audit(data, model, config, control, extension):
    groups = data["group"]
    rows = np.flatnonzero((np.arange(len(groups)) < data["n"])
                          & (groups != config["fold"]))
    blocks = np.stack([np.flatnonzero(groups[rows] == box)
                       for box in np.unique(groups[rows])])
    columns = COMMON + SETS[model]
    x = data["raw"][rows][:, [INPUTS.index(key) for key in columns]]
    x[:, 0] = np.log(x[:, 0])
    if model == "kF_kFfilt":
        x[:, -1] = np.log(x[:, -1] / x[:, -2] if config["ratio"] else x[:, -1])
    x = (x - x.mean(0)) / x.std(0)
    truth = transform_target(data["y"][rows])
    scale = truth.std(0)
    y = (truth - truth.mean(0)) / scale
    jac = data["jac"][rows] * scale

    def linear_loss(residual):
        dp = 100 * np.einsum("nka,na->nk", jac, residual)
        grad = (200 / dp.size) * np.einsum("nka,nk->na", jac, dp)
        return np.mean(dp**2), grad

    stage = config["stage"]
    loss = (nonlinear_objective(data, rows, truth, scale, stage == "E")
            if stage in "CDE" else linear_loss)
    options = dict(family=config["family"], fit_mean=stage != "A",
                   tune_nugget=stage in "DE")
    base_point = np.asarray(control["point"])
    base_loss = grouped_loss(base_point, x[:, :-1], y, blocks, loss, **options)[0]
    mixture = config["mixture"]
    # Infinite length gives exactly zero scaled coordinate for radial kernels.
    # A product mixture has the same limit at weight zero for any finite length.
    nested_point = np.insert(base_point, x.shape[1] - 1, 0.0 if mixture else np.inf)
    if mixture:
        nested_point = np.r_[nested_point, 0.0]
    boundary_loss = grouped_loss(nested_point, x, y, blocks, loss, mixture=mixture,
                                 **options)[0]
    np.testing.assert_allclose(base_loss, boundary_loss, rtol=1e-8, atol=1e-10)
    fitted_loss = grouped_loss(np.asarray(extension["point"]), x, y, blocks, loss,
                               mixture=mixture, **options)[0]
    return dict(control=float(base_loss), exact_boundary=float(boundary_loss),
                extension=float(fitted_loss),
                beats_control=bool(fitted_loss <= boundary_loss * 1.000001))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("extension", type=Path)
    args = parser.parse_args()
    base, config = (json.loads((p / "manifest.json").read_text())
                    for p in (args.control, args.extension))
    if base["model"] != "kF" or config["model"] == "kF":
        parser.error("Expected a kF control and an extended pressure model")
    for key in ("fold", "family", "stage", "cache"):
        if base[key] != config[key]:
            parser.error(f"Control must match extension on {key}")
    control, extension = (json.loads((p / "convergence.json").read_text())
                          for p in (args.control, args.extension))
    with np.load(args.cache) as archive:
        result = audit(dict(archive), config["model"], config, control, extension)
    (args.extension / "nested_control.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
