"""Reload a saved fold and predict in physical input coordinates."""
import argparse
import json
from pathlib import Path

import numpy as np

from grouped_gp import kernel
from nested_pressure import INPUTS, projection


def standardize(fit, config, raw):
    """Apply the saved feature transform and training standardization."""
    x = np.asarray(raw, dtype=float).copy()
    if x.shape[-1] != len(fit["labels"]):
        raise ValueError("Physical inputs must follow the bundle labels")
    x = np.atleast_2d(x)
    x[:, 0] = np.log(x[:, 0])
    if config["model"] == "kF_kFfilt":
        x[:, -1] = np.log(x[:, -1] / x[:, -2] if config["ratio"] else x[:, -1])
    x = (x - fit["center"]) / fit["spread"]
    if not np.all(np.isfinite(x)):
        raise ValueError("Input transformations must be finite")
    return x


def predict(fit, config, raw):
    """Return transformed Arinyo targets from inputs ordered by fit labels."""
    x = standardize(fit, config, raw)
    point = fit["point"]
    weight = point[-1] if config["mixture"] else None
    covariance = kernel(x, fit["x_train"], point[:x.shape[1]], config["family"], weight)
    return fit["mean"] + fit["scale"] * (fit["intercept"] + covariance @ fit["alpha"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("fit", type=Path)
    args = parser.parse_args()
    config = json.loads((args.fit / "manifest.json").read_text())
    with np.load(args.cache) as data, np.load(args.fit / "predictions.npz") as fit:
        rows = fit["rows"]
        columns = [INPUTS.index(label) for label in fit["labels"]]
        targets = predict(fit, config, data["raw"][rows][:, columns])
        project, _ = projection(data["kk"], data["mu"], data["weights"])
        spectra = np.asarray(project(targets, data["lin"][rows], data["growth"][rows]))
        np.testing.assert_allclose(targets, fit["target"], atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(spectra, fit["spectra"], atol=1e-12, rtol=1e-10)
        print(f"Verified physical-input reload for {len(rows)} rows")


if __name__ == "__main__":
    main()
