"""``forest_mpg7``: Arinyo-coefficient GP with seven inputs (the six of ``forest_mpg_gp`` plus the filtering scale).

Model (chosen in cup1d ``scripts/validation/forestflow_gp7``):

- targets: Arinyo coefficients of the joint-redshift fits (kmax_3d 4.5, kmax_1d 6 /Mpc; z-polynomial degrees
  5,5,4,3,3,3,3,1), in the ``forest_mpg_gp`` output transform (``log(-bias)``, ``log kvav``, standardized);
- inputs: ``Delta2_p, n_p, mF, sigT_Mpc, gamma, kF_Mpc, kF_filt_Mpc``; ``log Delta2_p`` and ``log kF_filt_Mpc``,
  then standardized. ``kF_filt_Mpc`` is the filtering wavenumber of :mod:`forestflow.emulator.filtering` (thermal
  history held above z = 4.5, z_r = 15 for every simulation);
- one ARD Matern-5/2 kernel of unit amplitude shared by the 8 outputs, zero mean, nugget ``noise2``; length scales
  and nugget minimize the grouped leave-one-simulation-out error on ln P1D (``scripts/training_emulators/
  train_forest_mpg7.py``).

The bundle is an ``.npz`` of plain arrays (no pickle): standardization, training inputs, the posterior weights
``W = (K + noise2 I)^-1 Y`` and the hyperparameters. Predictions are ``k(x, X) W`` back-transformed; the same
arrays give the frozen NumPy/JAX state of :mod:`forestflow.emulator.arinyo_gp_numerics`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from forestflow.conventions import ARINYO_PARAMETER_NAMES

INPUT_LABELS = ("Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc", "kF_filt_Mpc")
LOG_INPUTS = (True, False, False, False, False, False, True)
OUTPUT_LABELS = tuple(ARINYO_PARAMETER_NAMES)


def matern52(x1, x2, length_scale, xp=np):
    """Unit-amplitude ARD Matern-5/2 kernel matrix (exact at zero distance, safe gradients)."""
    d = (x1[:, None, :] - x2[None, :, :]) / length_scale
    r2 = xp.sum(d * d, axis=-1)
    r = xp.sqrt(xp.where(r2 > 0, r2, 1.0))
    s5 = np.sqrt(5.0)
    return xp.where(r2 > 0, (1.0 + s5 * r + 5.0 * r2 / 3.0) * xp.exp(-s5 * r), 1.0)


class ArinyoGP7Emulator:
    """Seven-input Arinyo GP (posterior mean only)."""

    uses_sampling: ClassVar[bool] = False

    def __init__(self, input_mean, input_std, output_mean, output_std, X_train, weights, length_scale, noise2,
                 metadata=None, input_labels=INPUT_LABELS, log_inputs=LOG_INPUTS, output_labels=OUTPUT_LABELS,
                 kernel="matern52", intercept=None, ratio_to=()):
        """``kernel``: ``matern52`` or ``rbf``; ``intercept`` (8,): constant mean of the standardized outputs (None: 0);
        ``ratio_to``: per input, the index of the input dividing it before the logarithm, or None."""
        self.input_labels = tuple(input_labels)
        self.log_inputs = tuple(bool(v) for v in log_inputs)
        self.output_labels = tuple(output_labels)
        self.input_mean, self.input_std = np.asarray(input_mean, float), np.asarray(input_std, float)
        self.output_mean, self.output_std = np.asarray(output_mean, float), np.asarray(output_std, float)
        self.X_train, self.weights = np.asarray(X_train, float), np.asarray(weights, float)
        self.length_scale, self.noise2 = np.asarray(length_scale, float), float(noise2)
        self.metadata = dict(metadata or {})
        self.kernel = str(kernel)
        self.intercept = np.zeros(len(self.output_labels)) if intercept is None else np.asarray(intercept, float)
        self.ratio_to = tuple(None if v is None or int(v) < 0 else int(v) for v in ratio_to)
        if self.kernel not in ("matern52", "rbf") or self.intercept.shape != (len(self.output_labels),) or (
                self.ratio_to and len(self.ratio_to) != len(self.input_labels)):
            raise ValueError("inconsistent kernel, intercept or ratio_to of a forest_mpg7 bundle")
        n_in = len(self.input_labels)
        if (self.input_mean.shape != (n_in,) or self.input_std.shape != (n_in,) or self.length_scale.shape != (n_in,)
                or self.X_train.shape[1] != n_in or self.weights.shape != (len(self.X_train), len(self.output_labels))):
            raise ValueError("inconsistent forest_mpg7 bundle arrays")

    # ------------------------------------------------------------ construction
    @classmethod
    def fit(cls, physical_inputs, transformed_targets, input_mean, input_std, output_mean, output_std,
            length_scale, noise2, metadata=None, input_labels=INPUT_LABELS):
        """Posterior weights for fixed hyperparameters.

        ``physical_inputs`` (n, n_in) in ``input_labels`` order (default :data:`INPUT_LABELS`; any subset, e.g. the
        six inputs of forest_mpg_gp); ``transformed_targets`` (n, 8) in the output
        transform (``log(-bias)``, ``log kvav``) before standardization; ``input_mean``/``input_std`` of the
        transformed inputs, ``output_mean``/``output_std`` of the transformed outputs.
        """
        from scipy.linalg import cho_factor, cho_solve

        log_inputs = tuple(LOG_INPUTS[INPUT_LABELS.index(n)] for n in input_labels)
        x = (_transform_inputs(np.asarray(physical_inputs, float), log_inputs, np) - input_mean) / input_std
        y = (np.asarray(transformed_targets, float) - output_mean) / output_std
        K = matern52(x, x, np.asarray(length_scale, float)) + float(noise2) * np.eye(len(x))
        W = cho_solve(cho_factor(K, lower=True), y)
        return cls(input_mean, input_std, output_mean, output_std, x, W, length_scale, noise2, metadata,
                   input_labels=input_labels, log_inputs=log_inputs)

    # ------------------------------------------------------------ prediction
    def _matrix(self, emu_params):
        single = isinstance(emu_params, Mapping)
        rows = [emu_params] if single else list(emu_params)
        if not rows:
            raise ValueError("at least one input mapping is required")
        matrix = np.array([[float(np.asarray(row[name])) for name in self.input_labels] for row in rows])
        return matrix, single

    def predict_physical(self, physical, xp=np):
        """Physical Arinyo coefficients ``(..., 8)`` from physical inputs ``(..., 7)``."""
        from forestflow.emulator.arinyo_gp_numerics import evaluate_numerical

        return evaluate_numerical(physical, self.numerical_state(xp=xp), xp=xp)

    def evaluate(self, emu_params: Mapping[str, float] | Sequence[Mapping[str, float]]):
        """Physical Arinyo coefficients keyed by output label (scalars for one mapping, arrays for a list)."""
        matrix, single = self._matrix(emu_params)
        out = np.asarray(self.predict_physical(matrix))
        result = {name: out[:, i] for i, name in enumerate(self.output_labels)}
        return {name: v[0] for name, v in result.items()} if single else result

    def numerical_state(self, *, xp=np):
        """Frozen arrays for exact NumPy/JAX mean inference (:mod:`forestflow.emulator.arinyo_gp_numerics`)."""
        from forestflow.emulator.arinyo_gp_numerics import ArinyoGPNumericalState

        def array(values):
            a = np.array(values, dtype=np.float64, copy=True)
            if xp is np:
                a.setflags(write=False)
                return a
            return xp.asarray(a)
        n_out = len(self.output_labels)
        return ArinyoGPNumericalState(
            self.input_labels, self.output_labels, array(self.input_mean), array(self.input_std),
            array(self.output_mean), array(self.output_std), array(self.X_train), array(self.weights),
            array(self.intercept), array(np.ones(n_out)), 1.0, array(self.length_scale), self.log_inputs,
            self.kernel, self.ratio_to)

    # ------------------------------------------------------------ metadata
    def _domain_value(self, name: str) -> Any:
        return self.metadata["model_domain"][name]

    kp_iMpc = property(lambda self: self._domain_value("kp_iMpc"))
    kmax_3d_iMpc = property(lambda self: self._domain_value("kmax_3d_iMpc"))
    kmax_1d_iMpc = property(lambda self: self._domain_value("kmax_1d_iMpc"))
    zmax = property(lambda self: self._domain_value("zmax"))
    list_sim_cube = property(lambda self: self._domain_value("list_sim_cube"))

    # ------------------------------------------------------------ storage
    def save(self, path: str | Path):
        path = Path(path)
        temporary = path.with_name(path.name + ".tmp.npz")
        np.savez(temporary, schema_version=1, input_labels=np.array(self.input_labels), log_inputs=np.array(self.log_inputs),
                 output_labels=np.array(self.output_labels), input_mean=self.input_mean, input_std=self.input_std,
                 output_mean=self.output_mean, output_std=self.output_std, X_train=self.X_train, weights=self.weights,
                 length_scale=self.length_scale, noise2=self.noise2, kernel=self.kernel, intercept=self.intercept,
                 ratio_to=np.array([-1 if v is None else v for v in self.ratio_to], int), metadata=json.dumps(self.metadata))
        temporary.replace(path)

    @classmethod
    def load(cls, path: str | Path):
        with np.load(Path(path), allow_pickle=False) as d:
            if int(d["schema_version"]) != 1:
                raise ValueError("unsupported forest_mpg7 bundle schema")
            return cls(d["input_mean"], d["input_std"], d["output_mean"], d["output_std"], d["X_train"], d["weights"],
                       d["length_scale"], float(d["noise2"]), json.loads(str(d["metadata"])),
                       tuple(str(v) for v in d["input_labels"]), tuple(bool(v) for v in d["log_inputs"]),
                       tuple(str(v) for v in d["output_labels"]),
                       # absent from the bundles written before the pressure campaign: Matern-5/2, zero mean, no ratio
                       kernel=str(d["kernel"]) if "kernel" in d else "matern52",
                       intercept=d["intercept"] if "intercept" in d else None,
                       ratio_to=d["ratio_to"].tolist() if "ratio_to" in d else ())


def _transform_inputs(physical, log_inputs, xp):
    return xp.stack(tuple(xp.log(physical[..., i]) if log else physical[..., i] for i, log in enumerate(log_inputs)), axis=-1)


def filtering_inputs(records, n_nodes=None, z_reion=None):
    """``kF_filt_Mpc`` of archive snapshots from each simulation's own snapshot history.

    ``records``: archive entries with ``sim_label``, ``z``, ``T0`` and ``cosmo_params``. The history of a simulation
    is built from all its snapshots with original mean flux (``T0`` does not depend on the mean-flux rescaling).
    ``z_reion``: heating onset, None for the common convention (``filtering.Z_REION``, forest_mpg7), or a mapping
    ``sim_label -> z_rei`` (forest_mpg7a: :func:`simulation_z_reion`).
    """
    from lace.cosmo.thermal_broadening import thermal_broadening_kms

    from forestflow.emulator import filtering as F

    n_nodes = F.N_NODES_TRAINING if n_nodes is None else n_nodes
    hist, cosmo = {}, {}
    for r in records:
        hist.setdefault(r["sim_label"], {})[round(float(r["z"]), 4)] = float(r["T0"])
        cosmo[r["sim_label"]] = r["cosmo_params"]
    funcs = {}
    for sim, h in hist.items():
        zs = np.array(sorted(h))
        funcs[sim] = F.snapshot_history(zs, thermal_broadening_kms(np.array([h[z] for z in zs])))
    out = np.empty(len(records))
    for i, r in enumerate(records):
        cp = cosmo[r["sim_label"]]
        zr = F.Z_REION if z_reion is None else float(z_reion[r["sim_label"]])
        out[i] = F.filtering_wavenumber_from_history(float(r["z"]), funcs[r["sim_label"]],
                                                     F.omega_m_cb(cp["ombh2"], cp["omch2"], cp["H0"]), cp["H0"], n_nodes,
                                                     z_reion=zr)[0]
    return out


def simulation_z_reion():
    """``sim_label -> z_rei`` of every MPG simulation (``data/mpg_reionization.csv``; mpg_reio: fitted value)."""
    from pathlib import Path

    import forestflow

    import csv

    path = Path(forestflow.__path__[0]).parent / "data" / "mpg_reionization.csv"
    with open(path) as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        return {row["sim_label"]: float(row["z_rei"]) for row in rows}
