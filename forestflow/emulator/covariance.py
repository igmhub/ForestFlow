"""
Leave-one-out covariance calculations for ForestFlow emulators.

Why the reference is the P1D of the Arinyo fit and not the simulation P1D
------------------------------------------------------------------------
The covariance enters the likelihood as the emulator error on a SMOOTH model P1D compared with the data. The simulation
P1D carries the cosmic variance of one realization (box size, seed), which is not an emulator error and must not be
counted: the fit to the simulation removes that noise. Measured 2026-12-19: fit/sim rms 0.98 / 0.59 / 0.71 % at
k 0.1-1 / 1-3 / 3-5.5 /Mpc for every emulator (it is the same simulations); emu/fit is what the emulator adds
(forest_mpg_gp 2.76 / 2.96 / 3.64 %, forest_mpg7 0.65 / 0.73 / 1.08 %). What this reference leaves out is the error of the
Arinyo model itself (the part of fit/sim that is not noise); separating it needs paired seeds (mpg_central vs mpg_seed).
"""

import numpy as np

from forestflow.emulator.loading import load_l1o_emulator
from forestflow.model.arinyo import ArinyoModel
from lace.cosmo import cosmology


def data_for_l10_forest(
    archive,
    emulator_label="forest_mpg_cinn",
    *,
    fit_label="arinyo_fixp3d",
    kmax_Mpc=4.0,
):
    """
    Evaluate ForestFlow L1O emulators against omitted simulations.

    Parameters
    ----------
    archive : GadgetArchive3D
        Archive supplying training snapshots and hypercube simulation labels.
    emulator_label : str, default: "forest_mpg_cinn"
        Emulator label, e.g. ``"forest_mpg_cinn"`` (cINN L1O bundles) or
        ``"forest_mpg_gp"`` (GP L1O bundles).
    fit_label : str, default: "arinyo_fixp3d"
        Snapshot key providing fitted Arinyo parameters for smooth P1D.
    kmax_Mpc : float, default: 4
        Strict upper P1D wavenumber cut in ``1 / Mpc``.

    Returns
    -------
    tuple
        Redshifts, selected k grid, original/smooth/emulated P1D arrays with
        shape ``(n_simulations, n_z, n_k)``, and an availability mask.

    Raises
    ------
    ValueError
        If reference snapshots are absent or selected k grids differ.
    """
    nsam = len(archive.list_sim_cube)
    suite = archive.list_sim_cube[0].split("_")[0]
    reference = [
        sample
        for sample in archive.training_data
        if sample["sim_label"] == f"{suite}_2"
        and sample.get("val_scaling", 1.0) == 1.0
    ]
    if not reference:
        raise ValueError(f"No reference snapshots found for {suite}_2.")

    zz = np.unique([sample["z"] for sample in reference])
    input_k_iMpc = reference[0]["k_iMpc"]
    select_k = (input_k_iMpc > 0) & (input_k_iMpc < kmax_Mpc)
    k_iMpc = input_k_iMpc[select_k]

    shape = (nsam, len(zz), len(k_iMpc))
    P1D_Mpc_orig = np.zeros(shape)
    P1D_Mpc_sm = np.zeros(shape)
    P1D_Mpc_emu = np.zeros(shape)
    mask = np.ones(shape[:2], dtype=bool)

    for isim, sim_label in enumerate(archive.list_sim_cube):
        print(sim_label)
        testing_data = [
            sample
            for sample in archive.training_data
            if sample["sim_label"] == sim_label
            and sample.get("val_scaling", 1.0) == 1.0
        ]
        if not testing_data:
            mask[isim] = False
            continue

        emulator = load_l1o_emulator(emulator_label, isim, sim_label)
        fiducial_cosmology = cosmology.Cosmology(
            cosmo_params_dict=testing_data[0]["cosmo_params"]
        )
        model = ArinyoModel(fiducial_cosmology)
        linear = model.linear.get_linear_theory(zz)

        for sample in testing_data:
            iz = np.argmin(np.abs(zz - sample["z"]))
            if abs(zz[iz] - sample["z"]) > 0.01:
                continue
            if not np.allclose(sample["k_iMpc"][select_k], k_iMpc):
                raise ValueError(f"k_iMpc differs for {sim_label}.")
            if fit_label not in sample:
                mask[isim, iz] = False
                continue

            P1D_Mpc_orig[isim, iz] = sample["P1D_Mpc"][select_k]
            P1D_Mpc_sm[isim, iz] = np.squeeze(
                model.P1D_Mpc(linear, sample["z"], k_iMpc, sample[fit_label])
            )
            emulator_input = {
                parameter: sample[parameter] for parameter in emulator.input_labels
            }
            arinyo_parameters = emulator.evaluate(emulator_input)
            P1D_Mpc_emu[isim, iz] = np.squeeze(
                model.P1D_Mpc(linear, sample["z"], k_iMpc, arinyo_parameters)
            )

    return zz, k_iMpc, P1D_Mpc_orig, P1D_Mpc_sm, P1D_Mpc_emu, mask
