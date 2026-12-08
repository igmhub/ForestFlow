"""Reference-value regression for the ``forest_mpg_gp`` P1D emulator.

The cosmology and IGM inputs are those of the MP-Gadget central simulation
(LaCE ``mpg_central``) at z = 3. The reference P1D was computed with this
code (December 2026) and is reproduced bit for bit across runs and thread
counts; the tolerance leaves room for CAMB/BLAS differences between machines.
"""

import numpy as np

from forestflow.emulator import P1DEmulator


CENTRAL_COSMOLOGY = {
    "H0": 67.0,
    "omch2": 0.11999994800000002,
    "ombh2": 0.022000140100000003,
    "mnu": 0.0,
    "omk": -5.551115123125783e-17,
    "As": 2.006055e-09,
    "ns": 0.967565,
    "nrun": 0.0,
    "w": -1.0,
}
CENTRAL_INPUT = {
    "Delta2_p": 0.3501252719027313,
    "n_p": -2.300047197725595,
    "mF": 0.6604100706377194,
    "sigT_Mpc": 0.12817463664956008,
    "gamma": 1.512170923999183,
    "kF_Mpc": 10.6348381789184,
}
Z = np.array([3.0])
K_IMPC = np.geomspace(0.1, 4.0, 8)
EXPECTED_P1D_MPC = np.array(
    [
        0.5598892957808731,
        0.5173359432715017,
        0.45041877533493,
        0.3688278562115029,
        0.2792965618063714,
        0.18845053274914583,
        0.1048591230498481,
        0.04126545533183663,
    ]
)


def test_forest_mpg_gp_p1d_reference():
    emulator = P1DEmulator("forest_mpg_gp")
    emulator.set_cosmology(CENTRAL_COSMOLOGY)
    emulator.set_linear_theory(Z)

    P1D_Mpc = emulator.emulate_p1d_Mpc(
        Z,
        K_IMPC[None, :],
        {name: np.array([value]) for name, value in CENTRAL_INPUT.items()},
    )

    assert P1D_Mpc.shape == (1, len(K_IMPC))
    np.testing.assert_allclose(P1D_Mpc[0], EXPECTED_P1D_MPC, rtol=1e-6)
