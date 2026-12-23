"""Frozen array-only inference state for the fitted Matérn-5/2 Arinyo GPs (``forest_mpg_gp``: six inputs from the
sklearn bundle; ``forest_mpg_gp_kfilt``: seven inputs, :mod:`forestflow.emulator.arinyo_gp_kfilt`)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from forestflow.conventions import ARINYO_PARAMETER_NAMES


INPUT_NAMES = ("Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc")


@dataclass(frozen=True)
class ArinyoGPNumericalState:
    """The deterministic prediction subset of one trusted sklearn bundle."""

    input_labels: tuple[str, ...]
    output_labels: tuple[str, ...]
    input_mean: object
    input_std: object
    output_mean: object
    output_std: object
    X_train: object
    alpha_coefficients: object
    y_train_mean: object
    y_train_std: object
    kernel_constant: float
    length_scale: object
    # inputs entering the standardization as their logarithm (forest_mpg_gp: Delta2_p only)
    log_inputs: tuple[bool, ...] = (True, False, False, False, False, False)
    # correlation function: "matern52" or "rbf" (exp(-r^2 / 2))
    kernel: str = "matern52"
    # per input, the index of the input it is divided by before the logarithm (None: used as it is), e.g.
    # ln(kF_filt / kF); empty: no ratios
    ratio_to: tuple = ()


def export_numerical_state(emulator, *, xp=np) -> ArinyoGPNumericalState:
    """Copy fitted state; sklearn and the transform stay on the host.

    The GP training nugget ``gp.alpha`` is deliberately not exported: mean
    inference uses ``gp.alpha_`` posterior coefficients. ``kernel_constant``
    is the fitted ``ConstantKernel.constant_value``, not its square root.
    """
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, Product

    gp = emulator.gp
    kernel = gp.kernel_
    if not (isinstance(kernel, Product) and isinstance(kernel.k1, ConstantKernel)
            and isinstance(kernel.k2, Matern) and kernel.k2.nu == 2.5):
        raise ValueError("numerical GP requires fitted ConstantKernel * Matern(nu=2.5)")
    if tuple(emulator.input_labels) != INPUT_NAMES or tuple(emulator.output_labels) != tuple(ARINYO_PARAMETER_NAMES):
        raise ValueError("numerical GP requires the ordered forest_mpg_gp labels")
    transform = emulator.transform
    def array(values):
        result = np.array(values, dtype=np.float64, copy=True)
        if xp is np:
            result.setflags(write=False)
            return result
        return xp.asarray(result)
    def stats(kind, labels):
        stored = getattr(transform, f"stand_{kind}")
        return array([stored["mean"][name] for name in labels]), array([stored["std"][name] for name in labels])
    input_mean, input_std = stats("input", INPUT_NAMES)
    output_mean, output_std = stats("output", ARINYO_PARAMETER_NAMES)
    scales = np.asarray(kernel.k2.length_scale, dtype=np.float64)
    if scales.shape != (len(INPUT_NAMES),) or np.any(scales <= 0):
        raise ValueError("fitted GP length scales have the wrong shape or sign")
    return ArinyoGPNumericalState(
        INPUT_NAMES, tuple(ARINYO_PARAMETER_NAMES), input_mean, input_std,
        output_mean, output_std, array(gp.X_train_), array(gp.alpha_),
        array(gp._y_train_mean), array(gp._y_train_std),
        float(kernel.k1.constant_value), array(scales),
    )


def transform_columns(physical, log_inputs, ratio_to=(), *, xp=np):
    """Inputs before standardization: divided by another input (``ratio_to``), then the logarithm (``log_inputs``)."""
    columns = []
    for i, log in enumerate(log_inputs):
        column = physical[..., i]
        if ratio_to and ratio_to[i] is not None:
            column = column / physical[..., ratio_to[i]]
        columns.append(xp.log(column) if log else column)
    return xp.stack(columns, axis=-1)


def transformed_inputs(physical, state: ArinyoGPNumericalState, *, xp=np):
    """Match ``Transf_data.transf_stand(..., type_stand='input')`` (log of the ``log_inputs``, then standardize)."""
    physical = xp.asarray(physical)
    transformed = transform_columns(physical, state.log_inputs, state.ratio_to, xp=xp)
    return (transformed - state.input_mean) / state.input_std


def posterior_mean(physical, state: ArinyoGPNumericalState, *, xp=np):
    """Exact fitted GP mean for one point or arbitrary leading batch axes.

    At zero distance, ``where`` chooses safe sqrt input before differentiation.
    This preserves the kernel value and its zero first derivative without an
    epsilon change to the fitted kernel.
    """
    x = transformed_inputs(physical, state, xp=xp)
    return posterior_mean_from_transformed(x, state, xp=xp)


def posterior_mean_from_transformed(x, state: ArinyoGPNumericalState, *, xp=np):
    """GP mean from standardized input, including exact training coordinates."""
    x = xp.asarray(x)
    flat = x.reshape((-1, len(state.input_labels)))
    delta = (flat[:, None, :] - state.X_train[None, :, :]) / state.length_scale
    r2 = xp.sum(delta * delta, axis=-1)
    if state.kernel == "rbf":
        kernel = state.kernel_constant * xp.exp(-0.5 * r2)
    elif state.kernel == "matern52":
        r = xp.sqrt(xp.where(r2 > 0, r2, 1.0))
        a = xp.sqrt(5.0)
        kernel = state.kernel_constant * xp.where(
            r2 > 0, (1.0 + a * r + 5.0 * r2 / 3.0) * xp.exp(-a * r), 1.0
        )
    else:
        raise ValueError(f"unknown GP kernel {state.kernel!r}")
    mean = kernel @ state.alpha_coefficients
    mean = mean * state.y_train_std + state.y_train_mean
    return mean.reshape(x.shape[:-1] + (len(state.output_labels),))


def physical_outputs(transformed_mean, state: ArinyoGPNumericalState, *, xp=np):
    """Match the stored inverse output standardization and log transforms."""
    transformed = xp.asarray(transformed_mean) * state.output_std + state.output_mean
    columns = [transformed[..., index] for index in range(len(state.output_labels))]
    columns[0] = -xp.exp(columns[0])  # bias = -exp(stored value)
    columns[4] = xp.exp(columns[4])   # kvav = exp(stored value)
    return xp.stack(columns, axis=-1)


def evaluate_numerical(physical, state: ArinyoGPNumericalState, *, xp=np):
    """Return physical Arinyo coefficients from input arrays ordered as ``state.input_labels``.

    States with their own ``evaluate`` (forest_mpg7b, :class:`forestflow.emulator.arinyo_gp7b.FrozenGP7b`) use it.
    """
    if hasattr(state, "evaluate"):
        return state.evaluate(physical, xp=xp)
    return physical_outputs(posterior_mean(physical, state, xp=xp), state, xp=xp)
