"""Compare the combined diagnostics with refits of the original design."""

import jax
import numpy as np
from numpy.testing import assert_allclose

from orthramp import condition, evaluate_amplitude, gaussian_gain, orthramp_gaussian


def test_conditional_gain_and_prior_rows_against_100_refits():
    @jax.jit
    def profile(y, j, k, mean, responses, sigma, fixed):
        out = orthramp_gaussian(
            y, j, responses, sigma, gaussian_modes=k, mode_mean=mean
        )
        g = out["normal_responses"]
        c = condition(g[:, :1], g[:, 1:], residual=out["normal_residual"])
        gains = evaluate_amplitude(c["score"], c["q"], fixed=fixed)
        split = gaussian_gain(c, fixed, ndata=y.size)
        return (
            gains["gain_free"],
            gains["gain_fixed"],
            split["delta_objective"],
            split["delta_chi2_data"],
            split["delta_chi2_prior"],
        )

    rng = np.random.default_rng(209)
    for _ in range(100):
        y, j, k, mean, x = [
            rng.normal(size=s) for s in [(12,), (12, 2), (12, 2), (2,), (12, 3)]
        ]
        sigma = rng.uniform(0.5, 2, y.size)
        fixed = rng.normal()
        # Independently fit the free baseline, Gaussian shifts and two competitors.
        rhs = np.r_[y / sigma, mean]
        z = np.column_stack((j, k, x[:, 1:])) / sigma[:, None]
        z = np.vstack((z, np.pad(np.eye(2), ((0, 0), (2, 2)))))
        target = np.r_[x[:, 0] / sigma, 0, 0]

        def refit(design, data):
            residual = data - design @ np.linalg.lstsq(design, data, rcond=None)[0]
            return residual**2

        before = refit(z, rhs)
        delta = before - refit(z, rhs - fixed * target)
        free = before.sum() - refit(np.column_stack((z, target)), rhs).sum()
        expected = [free, delta.sum(), delta.sum(), delta[:-2].sum(), delta[-2:].sum()]
        actual = profile(y, j, k, mean, x, sigma, fixed)
        assert_allclose(np.ravel(actual), expected, rtol=1e-10, atol=1e-10)
