"""Exact array-only posterior mean for the packaged forest_mpg_gp bundle."""

import numpy as np
import pytest

from forestflow.emulator.loading import load_emulator
from forestflow.emulator.arinyo_gp_numerics import (
    evaluate_numerical, posterior_mean, posterior_mean_from_transformed,
    transformed_inputs,
)


def _physical_from_training(state, rows):
    transformed = rows * state.input_std + state.input_mean
    result = np.array(transformed, copy=True)
    result[..., 0] = np.exp(result[..., 0])
    return result


def _records(values, names):
    return [dict(zip(names, row)) for row in values]


def test_numpy_gp_state_matches_existing_transforms_and_means():
    emulator = load_emulator("forest_mpg_gp")
    state = emulator.numerical_state()
    assert state.X_train.shape == (1661, 6)
    assert state.alpha_coefficients.shape == (1661, 8)
    assert not state.X_train.flags.writeable
    assert state.kernel_constant == emulator.gp.kernel_.k1.constant_value
    physical = _physical_from_training(state, state.X_train[[0, 3, 10]])
    physical = np.concatenate((physical, physical[1:2] * [1.01, 1, 1, 1, 1, 1]))
    records = _records(physical, state.input_labels)
    np.testing.assert_allclose(transformed_inputs(physical, state), emulator._input_matrix(records)[0], rtol=2e-13, atol=2e-13)
    transformed = posterior_mean(physical, state)
    reference = emulator.predict_transformed(records)
    np.testing.assert_allclose(transformed, emulator._posterior_mean(emulator._input_matrix(records)[0]), rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(transformed, np.column_stack([reference[name] for name in state.output_labels]), rtol=2e-12, atol=2e-12)
    result = evaluate_numerical(physical, state)
    physical_reference = emulator.evaluate(records)
    np.testing.assert_allclose(result, np.column_stack([physical_reference[name] for name in state.output_labels]), rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(evaluate_numerical(physical[0], state), result[0], rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(np.concatenate([evaluate_numerical(part, state) for part in np.array_split(physical, 2)]), result, rtol=2e-12, atol=2e-12)


def test_jax_gp_jit_batch_and_training_input_gradient():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    emulator = load_emulator("forest_mpg_gp")
    host = emulator.numerical_state()
    state = emulator.numerical_state(xp=jnp)
    physical = _physical_from_training(host, host.X_train[[0, 4, 17]])
    physical = np.concatenate((physical, physical[1:2] * [1.02, 1, 1, 1, 1, 1]))
    predict = jax.jit(lambda values: evaluate_numerical(values, state, xp=jnp))
    np.testing.assert_allclose(predict(physical), evaluate_numerical(physical, host), rtol=3e-12, atol=3e-12)
    np.testing.assert_allclose(predict(physical), np.concatenate((predict(physical[:2]), predict(physical[2:]))), rtol=0, atol=0)

    def scalar(values):
        return jnp.sum(posterior_mean(values, state, xp=jnp))

    for row in (physical[0], physical[-1]):
        gradient = np.asarray(jax.grad(scalar)(row))
        assert np.all(np.isfinite(gradient))
        finite = []
        for index in range(6):
            step = 1e-5 * max(abs(row[index]), 0.1)
            offset = np.eye(6)[index] * step
            finite.append((float(scalar(row + offset)) - float(scalar(row - offset))) / (2 * step))
        np.testing.assert_allclose(gradient, finite, rtol=3e-4, atol=3e-5)

    # This point is exactly one stored standardized training row, with r=0.
    exact = state.X_train[0]
    def at_transformed(values):
        return jnp.sum(posterior_mean_from_transformed(values, state, xp=jnp))
    exact_gradient = np.asarray(jax.grad(at_transformed)(exact))
    assert np.all(np.isfinite(exact_gradient))
    finite_exact = []
    for index in range(6):
        offset = np.eye(6)[index] * 1e-5
        finite_exact.append((float(at_transformed(exact + offset)) - float(at_transformed(exact - offset))) / 2e-5)
    np.testing.assert_allclose(exact_gradient, finite_exact, rtol=3e-4, atol=3e-5)
