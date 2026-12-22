"""Training cache with the joint-redshift Arinyo fits (targets of forest_mpg7a) in place of ``arinyo_fixp3d``.

python joint_targets_cache.py CACHE OUT.npz [--fits data/best_arinyo/joint_k3d4.5_k1d6.0]

Same rows, inputs, linear power and simulation spectra as CACHE; only the targets, their P1D (``reference``) and the
Jacobian change. The two target sets have different references, so compare emulators against ``simulation``.
"""
import argparse
from pathlib import Path

import forestflow
import numpy as np
from forestflow.archive.gadget_archive import GadgetArchive3D

from nested_pressure import projection, transform_target
from validate_cache import validate

FIT = "5543333_1"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fits", type=Path, default=Path(forestflow.__path__[0]).parent
                        / "data/best_arinyo/joint_k3d4.5_k1d6.0")
    args = parser.parse_args()
    with np.load(args.cache) as archive:
        data = dict(archive)
    records = GadgetArchive3D()
    flux = {(r["sim_label"], round(float(r["z"]), 3), int(r["ind_rescaling"])): float(r["val_scaling"])
            for r in records.training_data + sum((records.get_testing_data(s) for s in
                                                  ("mpg_central", "mpg_seed", "mpg_reio")), [])}
    table = {}
    for name in (f"joint_compare_{FIT}.npz", f"joint_compare_{FIT}_mpg_reio.npz"):
        with np.load(args.fits / name, allow_pickle=True) as fits:
            for label, values in zip(fits["labels"], fits[f"params_{FIT}"]):
                key = str(label[0]), round(float(label[1]), 3), int(label[2])
                table[key[0], key[1], round(flux[key], 3)] = values.astype(float)
    y = np.array([table[str(g), round(float(z), 3), round(float(f), 3)]
                  for g, z, f in zip(data["group"], data["z"], data["flux"])])
    project, jacobian = projection(data["kk"], data["mu"], data["weights"])
    target, inside = transform_target(y), (data["k"] >= 1) & (data["k"] < 5.5)
    parts = [slice(i, i + 48) for i in range(0, len(y), 48)]
    data["y"] = y
    data["reference"] = np.concatenate([np.asarray(project(target[p], data["lin"][p], data["growth"][p])) for p in parts])
    data["jac"] = np.concatenate([np.asarray(jacobian(target[p], data["lin"][p], data["growth"][p]))[:, inside]
                                  for p in parts])
    validate(data)
    np.savez_compressed(args.output, **data)
    print("saved", args.output, data["y"].shape)


if __name__ == "__main__":
    main()
