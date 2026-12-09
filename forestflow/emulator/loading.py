"""One entry point for loading any ForestFlow Arinyo-parameter emulator.

Most users want the default settings, so loading differs between emulators only
by ``emulator_label``::

    from forestflow.emulator import load_emulator

    emulator = load_emulator()                    # Gaussian process, "forest_mpg_gp"
    emulator = load_emulator("forest_mpg_cinn")   # cINN (2025 figures only)

Both return an object whose ``evaluate(emu_params)`` maps the six emulator
inputs to the eight Arinyo parameters. Options specific to one emulator are
passed as keyword arguments, only when needed.
"""

from __future__ import annotations

import os
from typing import Any

import forestflow
from forestflow.emulator.arinyo_gp import ArinyoGPEmulator
from forestflow.emulator.labels import DEFAULT_EMULATOR_KEY

# The cINN (torch) is imported only when a cINN emulator is requested, so the
# GP emulator loads without torch.

__all__ = ["EMULATOR_LABELS", "GP_EMULATOR_LABELS", "load_emulator", "load_l1o_emulator"]

#: Labels of the Gaussian-process emulators, stored in ``data/gp_emulators``.
GP_EMULATOR_LABELS = ("forest_mpg_gp",)
#: Labels of the emulators users are expected to choose between.
EMULATOR_LABELS = (DEFAULT_EMULATOR_KEY,) + GP_EMULATOR_LABELS


def gp_emulator_path(emulator_label: str) -> str:
    """Return the path of the GP bundle with the given label."""
    return os.path.join(
        os.path.dirname(forestflow.__path__[0]),
        "data",
        "gp_emulators",
        f"{emulator_label}.pkl",
    )


def load_emulator(emulator_label: str | None = "forest_mpg_gp", **kwargs: Any):
    """
    Load an Arinyo-parameter emulator by label, with default options.

    Parameters
    ----------
    emulator_label : str, default="forest_mpg_gp"
        ``"forest_mpg_cinn"`` loads the cINN (:class:`P3DEmulator`);
        ``"forest_mpg_gp"`` loads the Gaussian process
        (:class:`ArinyoGPEmulator`). Any other label is treated as a cINN
        bundle key, e.g. ``"l1O/forest_mpg_cinn_l1O_0"``. ``None`` loads a
        cINN from explicit ``model_path`` and ``transf_file`` keyword arguments.
    **kwargs
        Extra options forwarded to the emulator's constructor (cINN) or loader
        (GP), e.g. ``Nrealizations`` for the cINN. ``compile_model`` is
        accepted for every emulator and ignored by those that are not neural
        networks, so callers need not special-case the label.

    Returns
    -------
    P3DEmulator or ArinyoGPEmulator
        Emulator with ``evaluate``, ``input_labels``, ``output_labels``,
        ``uses_sampling`` and the training-domain metadata properties.
    """
    if emulator_label in GP_EMULATOR_LABELS:
        kwargs.pop("compile_model", None)
        return ArinyoGPEmulator.load(gp_emulator_path(emulator_label), **kwargs)
    from forestflow.emulator.p3d_cinn import P3DEmulator

    return P3DEmulator(key=emulator_label, **kwargs)


def load_l1o_emulator(emulator_label: str, simulation_index: int, simulation_label: str):
    """
    Load the leave-one-out emulator that excluded one hypercube simulation.

    Parameters
    ----------
    emulator_label : str
        Label of the full emulator, e.g. ``"forest_mpg_cinn"`` or
        ``"forest_mpg_gp"``.
    simulation_index, simulation_label : int, str
        Position and label of the excluded simulation, e.g. ``0`` and
        ``"mpg_0"``. cINN bundles are indexed by position (by label for
        ``mpg_central``, as ``scripts/training_emulators/train_emulator.py``
        names them), GP bundles by label.

    Notes
    -----
    L1O bundles are not tracked in git. GP ones are written by
    ``notebooks/arinyo_gp/04_l1o_validation.py`` to
    ``data/gp_emulators/l1O_<sim_label>.pkl``; cINN ones by
    ``scripts/training_emulators/train_emulator.py`` to
    ``data/emulator_models/l1O/``.
    """
    if emulator_label in GP_EMULATOR_LABELS:
        path = gp_emulator_path(f"l1O_{simulation_label}")
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"GP leave-one-out bundle {path} not found; it is not tracked in "
                "git, train it with notebooks/arinyo_gp/04_l1o_validation.py"
            )
        return ArinyoGPEmulator.load(path)
    from forestflow.emulator.p3d_cinn import P3DEmulator

    suffix = simulation_label if simulation_label == "mpg_central" else simulation_index
    return P3DEmulator(key=f"l1O/{emulator_label}_l1O_{suffix}")
