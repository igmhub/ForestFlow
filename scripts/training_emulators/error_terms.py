"""Write the error budget of a trained emulator, ``data/covariance/error_terms_<name>.npz``.

    python scripts/training_emulators/error_terms.py forest_mpg7a

Run it after training: it takes the leave-one-out arrays of ``l1O_cov_<name>.npy`` and evaluates the emulator in
mpg_seed. Definitions: :mod:`forestflow.emulator.error_terms`.
"""
import argparse
from pathlib import Path

import numpy as np

import forestflow
from forestflow.archive.gadget_archive import GadgetArchive3D
from forestflow.emulator import error_terms as T
from forestflow.emulator.arinyo_gp7 import filtering_inputs, simulation_z_reion
from forestflow.emulator.loading import load_emulator
from forestflow.fitting import ArinyoFitter
from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch, predict_batch

ROOT = Path(forestflow.__path__[0]).parent
FITS = ROOT / "data/best_arinyo/joint_k3d4.5_k1d6.0/joint_compare_5543333_1.npz"
FIT_KEY = "5543333_1"


def seed_errors(name, zz, k):
    """emulator / fit - 1 and fit / simulation - 1 in mpg_seed, ``(n_z, n_k)``."""
    import jax
    jax.config.update("jax_enable_x64", True)
    fits = np.load(FITS, allow_pickle=True)
    labels = fits["labels"]
    records = GadgetArchive3D(average="both").get_testing_data("mpg_seed")
    k_filt = filtering_inputs(records, z_reion=simulation_z_reion())
    rows, inputs, index = [], [], []
    emulator = load_emulator(name)
    for z in zz:
        j, = [j for j, r in enumerate(records) if np.isclose(r["z"], z) and int(r["ind_rescaling"]) == 0]
        i, = [i for i, l in enumerate(labels) if str(l[0]) == "mpg_seed" and np.isclose(float(l[1]), z) and int(l[2]) == 0]
        values = {**records[j], "kF_filt_Mpc": k_filt[j]}
        rows.append(records[j]); index.append(i)
        inputs.append([values[label] for label in emulator.input_labels])
    fitter = ArinyoFitter(kmax_3d=4.5, kmax_1d=6.0)
    geometry = FitGeometry.from_fitter(fitter, rows[0])
    if not np.allclose(geometry.k1d, k):
        raise ValueError("the leave-one-out covariance and the fits have different k")
    arinyo = np.asarray(emulator.predict_physical(np.asarray(inputs, float)))
    p1d = np.asarray(predict_batch(geometry, SnapshotBatch.from_snapshots(fitter, geometry, rows), arinyo)[1])
    fit = fits[f"model1_{FIT_KEY}"][index]
    return p1d / fit - 1, fit / fits["p1d"][index] - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name")
    name = parser.parse_args().name
    l1o = np.load(ROOT / f"data/covariance/l1O_cov_{name}.npy", allow_pickle=True).item()
    if not l1o["mask"].all():
        raise ValueError("missing snapshots in the leave-one-out covariance")
    zz, k = l1o["zz"], l1o["k_iMpc"]
    emu_fit = l1o["P1D_Mpc_emu"] / l1o["P1D_Mpc_sm"] - 1
    fit_sim = l1o["P1D_Mpc_sm"] / l1o["P1D_Mpc_orig"] - 1
    terms = T.build_error_terms(zz, k, emu_fit, fit_sim, *seed_errors(name, zz, k))
    path = ROOT / f"data/covariance/error_terms_{name}.npz"
    np.savez_compressed(path, emulator_label=name, **terms)

    print(f"mean leave-one-out error / its uncertainty, rms: {T.emulator_bias_significance(emu_fit):.2f} (1: no bias)")
    centred = [(e - e.mean(0)) for e in (emu_fit, fit_sim)]
    bands = ((0.09, 1), (1, 3), (3, 5.5))
    print(f"{'rms [%]':18s}" + "".join(f"k {a:g}-{b:g}".rjust(10) for a, b in bands))
    for label, cov in [(n, terms[n]) for n in T.TERMS] + [("baseline", T.sum_terms(terms, T.BASELINE_TERMS)), ("all", T.sum_terms(terms))]:
        var = np.diag(cov).reshape(len(zz), len(k))
        print(f"{label:18s}" + "".join(f"{100 * np.sqrt(var[:, (k >= a) & (k < b)].mean()):10.2f}" for a, b in bands))
    print(f"{'corr emu-arinyo':18s}" + "".join(
        f"{np.corrcoef(*(c[..., (k >= a) & (k < b)].ravel() for c in centred))[0, 1]:+10.2f}" for a, b in bands))
    print("saved", path)


if __name__ == "__main__":
    main()
