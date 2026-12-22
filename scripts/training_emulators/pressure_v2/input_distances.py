"""Measure mpg_reio distance from each model's training coordinates."""
import csv
import json
from pathlib import Path
import argparse

import numpy as np
from scipy.spatial.distance import cdist

from nested_pressure import INPUTS
from reload_fit import standardize


def distances(data, fit, config):
    groups = data["group"]
    rows = np.flatnonzero(groups == "mpg_reio")
    train = np.flatnonzero((np.arange(len(groups)) < data["n"])
                           & (groups != config["fold"]))
    if len(train) != len(fit["x_train"]):
        raise ValueError("Bundle training rows do not match cache")
    labels = fit["labels"].tolist()
    columns = [INPUTS.index(key) for key in labels]
    x = standardize(fit, config, data["raw"][rows][:, columns])
    np.testing.assert_allclose(
        standardize(fit, config, data["raw"][train][:, columns]), fit["x_train"],
        atol=1e-12, rtol=1e-12)
    lengths = np.exp(fit["point"][:len(labels)])
    pressure = [i for i, key in enumerate(labels)
                if key in ("kF_Mpc", "kF_filt_Mpc", "u0_eV_per_mp")]
    metrics = {
        "full_standardized": (x, fit["x_train"]),
        "full_ard": (x / lengths, fit["x_train"] / lengths),
        "pressure_standardized": (x[:, pressure], fit["x_train"][:, pressure]),
    }
    records = {int(row): dict(z=float(data["z"][row])) for row in rows}
    for metric, (validation, training) in metrics.items():
        matrix = cdist(validation, training)
        for i, row in enumerate(rows):
            j = int(np.argmin(matrix[i]))
            records[int(row)].update({
                metric: float(matrix[i, j]),
                f"{metric}_nearest_box": str(groups[train[j]]),
                f"{metric}_nearest_z": float(data["z"][train[j]]),
                f"{metric}_nearest_flux": float(data["flux"][train[j]]),
            })
    return sorted(records.values(), key=lambda row: row["z"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads((args.fit / "manifest.json").read_text())
    if config["fold"] != "full":
        parser.error("Use a full-hypercube bundle for the external stress test")
    with np.load(args.cache) as data, np.load(args.fit / "predictions.npz") as fit:
        records = distances(data, fit, config)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
