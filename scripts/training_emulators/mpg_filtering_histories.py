"""Filtering-scale histories of the MPG simulations with each simulation's own z_rei (forest_mpg7a).

    python scripts/training_emulators/mpg_filtering_histories.py

Writes ``data/mpg_filtering_histories.npy``: ``{sim_label: {"z": (n,), "kF_filt_Mpc": (n,)}}`` for the 30 hypercube
simulations, mpg_central, mpg_seed and mpg_reio, at their snapshot redshifts (the same values the forest_mpg7a
training uses: :func:`forestflow.emulator.arinyo_gp7.filtering_inputs` with :func:`simulation_z_reion`). cup1d reads
it for the fiducial history and the prior range of the sampled ``kF_filt_kms`` nodes.
"""
from pathlib import Path

import numpy as np

import forestflow
from forestflow.archive.gadget_archive import GadgetArchive3D
from forestflow.emulator.arinyo_gp7 import filtering_inputs, simulation_z_reion

ROOT = Path(forestflow.__path__[0]).parent


def main():
    archive = GadgetArchive3D(average="both")
    recs = (list(archive.training_data) + archive.get_testing_data("mpg_central") + archive.get_testing_data("mpg_seed")
            + archive.get_testing_data("mpg_reio"))
    recs = [r for r in recs if int(r["ind_rescaling"]) == 0]
    kf = filtering_inputs(recs, z_reion=simulation_z_reion())
    out = {}
    for r, v in zip(recs, kf):
        e = out.setdefault(str(r["sim_label"]), {})
        e[round(float(r["z"]), 4)] = float(v)
    hist = {sim: {"z": np.array(sorted(e, reverse=True)), "kF_filt_Mpc": np.array([e[z] for z in sorted(e, reverse=True)])}
            for sim, e in out.items()}
    path = ROOT / "data" / "mpg_filtering_histories.npy"
    np.save(path, hist, allow_pickle=True)
    print(f"saved {path}: {len(hist)} simulations")


if __name__ == "__main__":
    main()
