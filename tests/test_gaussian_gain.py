"""Verify the split by fitting the original augmented system twice."""

import jax
import numpy as np
import pytest
from numpy.testing import assert_allclose

from orthramp import gaussian_gain, orthramp_gaussian


def test_fixed_gain_matches_augmented_refits():
    rng = np.random.default_rng(113)
    y, j, k, x = [rng.normal(size=s) for s in [(9,), (9, 2), (9, 2), (9, 3)]]
    sigma = np.linspace(0.3, 2, y.size)
    mean = np.array([0.5, -0.25])
    out = orthramp_gaussian(y, j, x, sigma, gaussian_modes=k, mode_mean=mean)
    amplitudes = np.array([1, -0.5, 0.3])
    gains = jax.jit(gaussian_gain, static_argnames="ndata")(
        out, amplitudes, ndata=y.size
    )
    design = np.block(
        [[j / sigma[:, None], k / sigma[:, None]], [np.zeros((2, 2)), np.eye(2)]]
    )

    def refit(residual):
        rhs = np.r_[residual / sigma, mean]
        fit = np.linalg.lstsq(design, rhs, rcond=None)[0]
        terms = (rhs - design @ fit) ** 2
        return np.array([terms[:-2].sum(), terms[-2:].sum(), terms.sum()])

    for i, amplitude in enumerate(amplitudes):
        expected = refit(y) - refit(y - x[:, i] * amplitude)
        assert_allclose(
            [
                gains["delta_chi2_data"][i],
                gains["delta_chi2_prior"][i],
                gains["delta_objective"][i],
            ],
            expected,
            rtol=1e-10,
            atol=1e-10,
        )
    optimum = gaussian_gain(out, out["amplitude"], ndata=y.size)
    for key, value in optimum.items():
        assert_allclose(value, out[key], atol=1e-12)


def test_no_prior_rows_and_invalid_arguments():
    out = orthramp_gaussian(
        [2], np.empty((1, 0)), [[1, -1]], [1], gaussian_modes=np.empty((1, 0))
    )
    gains = gaussian_gain(out, 1, ndata=1)
    assert_allclose(gains["delta_chi2_data"], [3, -5])
    assert_allclose(gains["delta_chi2_prior"], 0)
    for ndata in [0, 2, 0.5]:
        with pytest.raises(ValueError, match="ndata"):
            gaussian_gain(out, 1, ndata=ndata)
    with pytest.raises(ValueError, match="amplitude"):
        gaussian_gain(out, np.nan, ndata=1)
