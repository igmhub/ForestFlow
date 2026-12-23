"""``forest_mpg7b``: forest_mpg7 with a linear mean and a controlled extrapolation.

Same seven inputs as :mod:`forestflow.emulator.arinyo_gp7` (``Delta2_p, n_p, mF, sigT_Mpc, gamma, kF_Mpc,
kF_filt_Mpc``), with these changes (cup1d ``scripts/validation/forestflow_gp7b``):

- inputs: ``ln Delta2_p``, ``n_p``, ``ln tau_eff = ln(-ln mF)`` (not mF: linear extrapolation in ln tau is close to
  a power law), ``sigT_Mpc``, ``gamma``, ``kF_Mpc``, ``ln kF_filt_Mpc``; standardized over the training rows;
- outputs: the logarithm of every one-signed Arinyo coefficient (``ln(-bias)``, ``ln(-bias_eta)``, ``ln q1``,
  ``ln kvav``, ``ln av``, ``ln kp``), ``q2`` and ``bv`` linear; standardized;
- model, per standardized output: ``f(x) = m(x) + w(x) r(x)``, with ``m(x) = h(x) beta`` linear in the standardized
  inputs (``h = [1, x]``) and ``r`` a zero-mean residual GP (Matern-5/2, ARD, amplitude ``a2``, shared by the 8
  outputs). The linear coefficients are fitted together with the GP (a diffuse Gaussian prior of variance
  ``sigma_beta2`` on beta: the GP of kernel ``a2 k + sigma_beta2 h h^T``, i.e. generalized least squares).
  Training covariance: ``a2 k + sim2 S + noise2 I + sigma_beta2 H H^T``, where ``S`` couples the rows of the same
  simulation (one offset per simulation: cosmic variance of a box and its correlated fit errors across redshifts
  and mean-flux rescalings); the ``sim2`` term does not enter predictions at new points;
- blend: ``w(x)`` is a smooth step of the soft-minimum distance ``d(x)`` from x to the training rows (standardized
  units): ``w = 1 / (1 + exp((d - d0) / width))``. Inside the training cloud ``w = 1`` (the GP, as forest_mpg7);
  beyond ``d0`` the residual is switched off and the emulator follows the linear model, so its derivatives tend
  to the constant ``beta``. Distance to the training rows, not to their centre: the training inputs lie along a
  thin curved tube (they follow z together).

Bundle: ``.npz`` of plain arrays. Exact NumPy/JAX evaluation by :meth:`FrozenGP7b.evaluate` (the
``numerical_state``); :func:`forestflow.emulator.arinyo_gp_numerics.evaluate_numerical` dispatches to it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from forestflow.conventions import ARINYO_PARAMETER_NAMES
from forestflow.emulator.arinyo_gp7 import INPUT_LABELS, matern52

OUTPUT_LABELS = tuple(ARINYO_PARAMETER_NAMES)
#: per input: "log", "lntau" (ln(-ln x)) or "lin"
INPUT_TRANSFORMS = ("log", "lin", "lntau", "lin", "lin", "lin", "log")
#: per output: "logneg" (ln(-x)), "log" or "lin"
OUTPUT_TRANSFORMS = ("logneg", "logneg", "log", "lin", "log", "log", "lin", "log")  # in OUTPUT_LABELS order
#: the transforms of forest_mpg7 (mF input; only bias and kvav in log), for comparisons
INPUT_TRANSFORMS_MPG7 = ("log", "lin", "lin", "lin", "lin", "lin", "log")
OUTPUT_TRANSFORMS_MPG7 = ("logneg", "lin", "lin", "lin", "log", "lin", "lin", "lin")
#: forest_mpg7's plus the log of -bias_eta and kp (both far from zero over the training set)
OUTPUT_TRANSFORMS_MID = ("logneg", "logneg", "lin", "lin", "log", "lin", "lin", "log")


def transform_inputs(physical, kinds=INPUT_TRANSFORMS, xp=np):
    """Transformed (not standardized) inputs ``(..., 7)`` from physical inputs in :data:`INPUT_LABELS` order."""
    physical = xp.asarray(physical)
    cols = []
    for i, kind in enumerate(kinds):
        v = physical[..., i]
        cols.append(xp.log(v) if kind == "log" else xp.log(-xp.log(v)) if kind == "lntau" else v)
    return xp.stack(cols, axis=-1)


def transform_outputs(params, kinds=OUTPUT_TRANSFORMS):
    """Transformed outputs ``(n, 8)`` of physical Arinyo coefficients (NumPy, training)."""
    params = np.asarray(params, float)
    out = params.copy()
    for i, kind in enumerate(kinds):
        if kind == "logneg":
            out[:, i] = np.log(-params[:, i])
        elif kind == "log":
            out[:, i] = np.log(params[:, i])
    return out


def physical_outputs(transformed, kinds=OUTPUT_TRANSFORMS, xp=np):
    """Physical Arinyo coefficients from transformed outputs ``(..., 8)``."""
    cols = []
    for i, kind in enumerate(kinds):
        v = transformed[..., i]
        cols.append(-xp.exp(v) if kind == "logneg" else xp.exp(v) if kind == "log" else v)
    return xp.stack(cols, axis=-1)


def soft_min_distance(x, X_train, h, xp=np):
    """Smooth minimum over training rows of the Euclidean distance, ``-h ln sum exp(-r / h)`` (``(n,)``)."""
    d = x[:, None, :] - X_train[None, :, :]
    r = xp.sqrt(xp.sum(d * d, axis=-1) + 1e-12)
    rmin = xp.min(r, axis=1, keepdims=True)
    return rmin[:, 0] - h * xp.log(xp.sum(xp.exp(-(r - rmin) / h), axis=1))


def blend_weight(x, X_train, d0, width, h, xp=np):
    """``w(x)``: 1 inside the training cloud, 0 beyond ``d0`` (smooth step of width ``width``)."""
    if not np.isfinite(d0):
        return xp.ones(x.shape[0])
    d = soft_min_distance(x, X_train, h, xp=xp)
    return 0.5 * (1.0 - xp.tanh(0.5 * (d - d0) / width))  # = 1 / (1 + exp((d - d0) / width)), no overflow


def features(x, xp=np):
    """Linear-mean basis ``h(x) = [1, x]`` (``(n, 8)``)."""
    return xp.concatenate([xp.ones(x.shape[:-1] + (1,)), x], axis=-1)


@dataclass(frozen=True)
class FrozenGP7b:
    """Frozen arrays of a fitted forest_mpg7b (NumPy or JAX); :meth:`evaluate` gives physical coefficients."""

    input_labels: tuple
    output_labels: tuple
    input_mean: object
    input_std: object
    output_mean: object
    output_std: object
    X_train: object
    alpha: object        # (n_train, 8): weights of the residual GP
    beta: object         # (8, 8): linear-mean coefficients, features x outputs
    length_scale: object
    amplitude2: float
    d0: float
    width: float
    soft_h: float
    input_transforms: tuple = INPUT_TRANSFORMS
    output_transforms: tuple = OUTPUT_TRANSFORMS

    def standardized(self, physical, xp=np):
        return (transform_inputs(physical, self.input_transforms, xp=xp) - self.input_mean) / self.input_std

    def parts(self, x, xp=np):
        """Linear mean, residual GP and blend weight at standardized inputs ``x`` ``(n, 7)``."""
        lin = features(x, xp=xp) @ self.beta
        res = (self.amplitude2 * matern52(x, self.X_train, self.length_scale, xp=xp)) @ self.alpha
        w = blend_weight(x, self.X_train, self.d0, self.width, self.soft_h, xp=xp)
        return lin, res, w

    def evaluate(self, physical, xp=np):
        physical = xp.asarray(physical)
        x = self.standardized(physical, xp=xp)
        flat = x.reshape((-1, len(self.input_labels)))
        lin, res, w = self.parts(flat, xp=xp)
        y = (lin + w[:, None] * res) * self.output_std + self.output_mean
        return physical_outputs(y, self.output_transforms, xp=xp).reshape(physical.shape[:-1] + (len(self.output_labels),))


class ArinyoGP7bEmulator:
    """forest_mpg7b (posterior mean only); same interface as :class:`forestflow.emulator.arinyo_gp7.ArinyoGP7Emulator`."""

    uses_sampling: ClassVar[bool] = False
    #: no ``log_inputs`` attribute: cup1d's prepared path reads :meth:`numerical_state` only

    def __init__(self, input_mean, input_std, output_mean, output_std, X_train, alpha, beta, length_scale,
                 amplitude2, d0, width, soft_h, metadata=None, input_transforms=INPUT_TRANSFORMS,
                 output_transforms=OUTPUT_TRANSFORMS, input_labels=INPUT_LABELS):
        # input_labels: any subset of INPUT_LABELS (forest_mpg7b: the six of forest_mpg_gp; forest_mpg7ab: all seven)
        self.input_labels, self.output_labels = tuple(input_labels), tuple(OUTPUT_LABELS)
        self.input_mean, self.input_std = np.asarray(input_mean, float), np.asarray(input_std, float)
        self.output_mean, self.output_std = np.asarray(output_mean, float), np.asarray(output_std, float)
        self.X_train, self.alpha, self.beta = (np.asarray(a, float) for a in (X_train, alpha, beta))
        self.length_scale = np.asarray(length_scale, float)
        self.amplitude2, self.d0, self.width, self.soft_h = float(amplitude2), float(d0), float(width), float(soft_h)
        self.metadata = dict(metadata or {})
        self.input_transforms, self.output_transforms = tuple(input_transforms), tuple(output_transforms)
        if len(self.input_transforms) != len(self.input_labels):
            raise ValueError("one input transform per input label")
        n_in, n_out = len(self.input_labels), len(self.output_labels)
        if (self.X_train.shape[1] != n_in or self.alpha.shape != (len(self.X_train), n_out)
                or self.beta.shape != (n_in + 1, n_out) or self.length_scale.shape != (n_in,)):
            raise ValueError("inconsistent forest_mpg7b bundle arrays")

    # ------------------------------------------------------------ construction
    @staticmethod
    def training_covariance(x, sims, length_scale, amplitude2, sim2, noise2, sigma_beta2, xp=np):
        """``a2 k + sim2 S + noise2 I + sigma_beta2 H H^T`` of standardized inputs ``x`` and simulation labels."""
        H = features(x, xp=xp)
        S = (sims[:, None] == sims[None, :]).astype(float)
        return (amplitude2 * matern52(x, x, length_scale, xp=xp) + sim2 * xp.asarray(S)
                + noise2 * xp.eye(len(x)) + sigma_beta2 * H @ H.T)

    @classmethod
    def fit(cls, x, y, sims, input_mean, input_std, output_mean, output_std, hyper, blend, metadata=None,
            input_transforms=INPUT_TRANSFORMS, output_transforms=OUTPUT_TRANSFORMS, input_labels=INPUT_LABELS):
        """Weights for fixed hyperparameters.

        ``x``, ``y``: standardized inputs and outputs of the training rows; ``sims``: their simulation labels;
        ``hyper``: dict with ``length_scale, amplitude2, sim2, noise2, sigma_beta2``; ``blend``: dict with
        ``d0, width, soft_h`` (``d0 = inf`` disables the blend).
        """
        from scipy.linalg import cho_factor, cho_solve

        sims = np.asarray(sims)
        K = cls.training_covariance(x, sims, np.asarray(hyper["length_scale"]), hyper["amplitude2"], hyper["sim2"],
                                    hyper["noise2"], hyper["sigma_beta2"])
        a_tot = cho_solve(cho_factor(K, lower=True), y)
        beta = hyper["sigma_beta2"] * features(x).T @ a_tot
        meta = dict(metadata or {})
        meta.update({"hyper": {k: (np.asarray(v).tolist()) for k, v in hyper.items()}, "blend": dict(blend)})
        return cls(input_mean, input_std, output_mean, output_std, x, a_tot, beta, hyper["length_scale"],
                   hyper["amplitude2"], blend["d0"], blend["width"], blend["soft_h"], meta, input_transforms,
                   output_transforms, input_labels)

    # ------------------------------------------------------------ prediction
    def numerical_state(self, *, xp=np):
        """Frozen arrays for exact NumPy/JAX inference (:class:`FrozenGP7b`)."""
        conv = (lambda a: np.array(a, dtype=np.float64)) if xp is np else (lambda a: xp.asarray(np.array(a, np.float64)))
        return FrozenGP7b(self.input_labels, self.output_labels, conv(self.input_mean), conv(self.input_std),
                          conv(self.output_mean), conv(self.output_std), conv(self.X_train), conv(self.alpha),
                          conv(self.beta), conv(self.length_scale), self.amplitude2, self.d0, self.width, self.soft_h,
                          self.input_transforms, self.output_transforms)

    def predict_physical(self, physical, xp=np):
        return self.numerical_state(xp=xp).evaluate(physical, xp=xp)

    def evaluate(self, emu_params: Mapping[str, float] | Sequence[Mapping[str, float]]):
        single = isinstance(emu_params, Mapping)
        rows = [emu_params] if single else list(emu_params)
        matrix = np.array([[float(np.asarray(r[n])) for n in self.input_labels] for r in rows])
        out = np.asarray(self.predict_physical(matrix))
        result = {name: out[:, i] for i, name in enumerate(self.output_labels)}
        return {name: v[0] for name, v in result.items()} if single else result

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
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, schema_version=1, model="forest_mpg7b", input_mean=self.input_mean, input_std=self.input_std,
                 output_mean=self.output_mean, output_std=self.output_std, X_train=self.X_train, alpha=self.alpha,
                 beta=self.beta, length_scale=self.length_scale, amplitude2=self.amplitude2, d0=self.d0,
                 width=self.width, soft_h=self.soft_h, metadata=json.dumps(self.metadata),
                 input_transforms=np.array(self.input_transforms), output_transforms=np.array(self.output_transforms),
                 input_labels=np.array(self.input_labels))
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path):
        with np.load(Path(path), allow_pickle=False) as d:
            if int(d["schema_version"]) != 1 or str(d["model"]) != "forest_mpg7b":
                raise ValueError("not a forest_mpg7b bundle (schema 1)")
            return cls(d["input_mean"], d["input_std"], d["output_mean"], d["output_std"], d["X_train"], d["alpha"],
                       d["beta"], d["length_scale"], float(d["amplitude2"]), float(d["d0"]), float(d["width"]),
                       float(d["soft_h"]), json.loads(str(d["metadata"])),
                       tuple(str(v) for v in d["input_transforms"]), tuple(str(v) for v in d["output_transforms"]),
                       tuple(str(v) for v in d["input_labels"]) if "input_labels" in d else INPUT_LABELS)
