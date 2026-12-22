"""Validate the simulation/epoch/flux grid before any optimization."""
import argparse
from pathlib import Path

import numpy as np


def validate(data):
    n = int(data["n"])
    group = data["group"]
    cube = group[:n]
    names, counts = np.unique(cube, return_counts=True)
    if n != 1650 or len(names) != 30 or not np.all(counts == 55):
        raise ValueError("Expected 30 training simulations with 55 rows per simulation")
    redshift, flux = data["z"], data["flux"]
    z = np.unique(redshift[:n])
    f = np.unique(flux[:n])
    if len(z) != 11 or len(f) != 5 or not np.any(np.isclose(f, 1)):
        raise ValueError("Expected eleven redshifts and five fluxes including nominal")
    grid = {(zi, fi) for zi in z for fi in f}
    for name in names:
        rows = np.flatnonzero(cube == name)
        if set(zip(redshift[rows], flux[rows])) != grid:
            raise ValueError(f"{name} has missing or repeated redshift/flux keys")
    external = {"mpg_central", "mpg_seed", "mpg_reio"}
    if set(group[n:]) != external or set(names) & external:
        raise ValueError("Stress-test boxes must be disjoint from the training suite")
    for name in external:
        rows = np.flatnonzero(group == name)
        if len(rows) != len(z) or not np.array_equal(np.sort(redshift[rows]), z):
            raise ValueError(f"Unexpected stress-test redshift coverage for {name}")
        if not np.all(np.isclose(flux[rows], 1)):
            raise ValueError(f"Non-nominal stress-test row for {name}")
    raw = data["raw"]
    # Fixed order from nested_pressure.INPUTS.
    if not np.all(np.isfinite(raw)) or not np.all(raw[:, [0, 5, 6, 7]] > 0):
        raise ValueError("Expected finite inputs and positive power/pressure scales")
    for key in ("reference", "simulation"):
        values = data[key]
        if values.shape != (len(group), len(data["k"])):
            raise ValueError(f"Unexpected shape for {key}")
        if not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError(f"Expected finite positive spectra for {key}")
    return names


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    with np.load(args.cache) as archive:
        print(f"Validated {len(validate(archive))} training boxes and three stress tests")
