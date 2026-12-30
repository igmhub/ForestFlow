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

import numpy as np
from typing import Any

import forestflow
from forestflow.emulator.arinyo_gp import ArinyoGPEmulator
from forestflow.emulator.labels import DEFAULT_EMULATOR_KEY

# The cINN (torch) is imported only when a cINN emulator is requested, so the
# GP emulator loads without torch.

__all__ = ["EMULATOR_LABELS", "GP_EMULATOR_LABELS", "load_emulator", "load_l1o_emulator"]

#: Labels of the Gaussian-process emulators, stored in ``data/gp_emulators``: ``forest_mpg_gp`` (sklearn pickle,
#: six inputs), ``forest_mpg7`` (``.npz`` arrays, seven inputs with the filtering scale; :mod:`.arinyo_gp7`) and
#: ``forest_mpg7a``: forest_mpg7 trained with each simulation's own z_rei (kF_filt sampled in inference);
#: ``forest_mpg7b``: linear mean + residual GP on the six forest_mpg_gp inputs (:mod:`.arinyo_gp7b`, no blend);
#: ``forest_mpg7ab``: the same on seven inputs with forest_mpg7a's filtering scale. Any ``forest_mpg7*`` label is an
#: ``.npz`` bundle (``forest_mpg7p_ratio``, ``forest_mpg7p_u0``, ``forest_mpg7p_kfilt``: the pressure campaign,
#: ``scripts/training_emulators/pressure_v2/export_bundles.py``), and so is ``forest_mpg_u0``, the production emulator
#: with the configuration of forest_mpg7p_u0 and more training boxes (``pressure_v2/production.py``), and
#: ``forest_mpg_kF``, its control without u0 (the six forest_mpg_gp inputs, same training boxes); the class comes from the bundle's ``model`` tag.
GP_EMULATOR_LABELS = ("forest_mpg_gp", "forest_mpg7", "forest_mpg7a", "forest_mpg7b", "forest_mpg7ab", "forest_mpg_u0",
                      "forest_mpg_kF")
_NPZ_GP_LABELS = ("forest_mpg7", "forest_mpg7a", "forest_mpg7b", "forest_mpg7ab", "forest_mpg_u0", "forest_mpg_kF")
#: Labels of the emulators users are expected to choose between.
EMULATOR_LABELS = (DEFAULT_EMULATOR_KEY,) + GP_EMULATOR_LABELS


def _is_npz_gp(emulator_label: str) -> bool:
    """forest_mpg_u0, forest_mpg_kF and forest_mpg7* labels (registered ones and trial variants such as forest_mpg7a_opt) are .npz bundles."""
    return emulator_label in _NPZ_GP_LABELS or str(emulator_label).startswith("forest_mpg7")


def gp_emulator_path(emulator_label: str) -> str:
    """Return the path of the GP bundle with the given label."""
    return os.path.join(
        os.path.dirname(forestflow.__path__[0]),
        "data",
        "gp_emulators",
        f"{emulator_label}.npz" if _is_npz_gp(emulator_label) else f"{emulator_label}.pkl",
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
    if _is_npz_gp(emulator_label):
        kwargs.pop("compile_model", None)
        path = gp_emulator_path(emulator_label)
        # the class from the bundle's own tag, not the label (forest_mpg7ab is a linear-mean bundle)
        with np.load(path, allow_pickle=False) as d:
            linear_mean = "model" in d and str(d["model"]) == "forest_mpg7b"
        if linear_mean:
            from forestflow.emulator.arinyo_gp7b import ArinyoGP7bEmulator

            return ArinyoGP7bEmulator.load(path, **kwargs)
        from forestflow.emulator.arinyo_gp7 import ArinyoGP7Emulator

        return ArinyoGP7Emulator.load(path, **kwargs)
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
