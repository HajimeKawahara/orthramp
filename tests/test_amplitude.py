"""Check signed and bounded gains without refitting the baseline."""

import jax
import numpy as np
import pytest
from numpy.testing import assert_allclose

from orthramp import evaluate_amplitude, orthramp


def test_three_pixels_and_negative_score():
    out = orthramp(
        [0.5, -1, 0.5], [[1, -1], [1, 0], [1, 1]], [[-1], [-3], [-1]], [1] * 3
    )
    fit = evaluate_amplitude(out["score"], out["q"], fixed=1)
    assert_allclose(fit["a_free"], [0.75])
    assert_allclose(fit["gain_free"], [1.5])
    assert_allclose(fit["gain_fixed"], [4 / 3])
    assert_allclose(fit["loss_fixed"], [1 / 6])
    assert "gain_bounded" not in fit
    out = orthramp([-1], np.empty((1, 0)), [[2]], [1], nonnegative=True)
    fit = evaluate_amplitude(out["score"], out["q"], fixed=1, lower=0.5, upper=1)
    assert_allclose(out["delta_chi2"], [0])
    assert_allclose(fit["gain_free"], [1])
    assert_allclose(fit["gain_fixed"], [-8])
    assert_allclose(fit["gain_bounded"], [-3])
    assert_allclose(evaluate_amplitude(-2, 4, lower=0)["gain_bounded"], 0)
    assert_allclose(evaluate_amplitude(2, 4, upper=0.25)["a_bounded"], 0.25)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batched_matches_scalar_and_c24(dtype):
    h = np.array([11.095, 60, 0], dtype=dtype)
    q = np.array([31.127, 100, 0], dtype=dtype)
    fixed = np.array([1, 1, -2], dtype=dtype)
    upper = np.array([0.25, 1, 1], dtype=dtype)
    fit = jax.jit(evaluate_amplitude)(h, q, fixed=fixed, lower=0, upper=upper)
    assert_allclose(fit["resolved"], [True, True, False])
    assert_allclose(fit["a_free"], [11.095 / 31.127, 0.6, np.nan], rtol=1e-6)
    assert_allclose(fit["a_bounded"], [0.25, 0.6, np.nan])
    assert_allclose(fit["gain_fixed"], [-8.937, 20, 0], atol=1e-5)
    assert_allclose(fit["loss_fixed"], [12.89, 16, 0], atol=0.005)
    for i in range(3):
        one = evaluate_amplitude(h[i], q[i], fixed=fixed[i], lower=0, upper=upper[i])
        for name, value in one.items():
            assert_allclose(fit[name][i], value, rtol=1e-6)


@pytest.mark.parametrize(
    "h, q, options",
    [
        (1, -1, {}),
        (1, 0, {}),
        (1, np.inf, {}),
        (np.nan, 1, {}),
        ([1], [1, 2], {}),
        (1, 1, {"fixed": np.inf}),
        (1, 1, {"lower": np.nan}),
        (1, 1, {"upper": 1j}),
        ([1, 2], [1, 2], {"lower": 0, "upper": [1, -1]}),
    ],
)
def test_invalid_inputs(h, q, options):
    with pytest.raises(ValueError):
        evaluate_amplitude(h, q, **options)
