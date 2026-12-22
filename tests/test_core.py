"""Check OrthRAMP against linear inference identities."""

import jax
import numpy as np
import pytest
from numpy.testing import assert_allclose

from orthramp import (
    normal_space_diagnostics,
    orthramp,
    orthramp_compare,
    orthramp_gaussian,
)


def test_original_name_is_an_alias():
    assert normal_space_diagnostics is orthramp


def test_orthramp_three_bins():
    # The mean absorption shifts the intercept.
    jac = np.array([[1, -1], [1, 0], [1, 1]])
    g = np.array([[-1], [-3], [-1]])
    out = orthramp([0.5, -1, 0.5], jac, g, [1, 1, 1])
    assert_allclose(out["normal_responses"][:, 0], [2 / 3, -4 / 3, 2 / 3])
    assert_allclose(out["absorption"][:, 0], [-5 / 3, 0], atol=1e-14)
    assert_allclose(out["q"], [8 / 3])
    assert_allclose(out["eta"], [8 / 33])
    assert_allclose(out["score"], [2])
    assert_allclose(out["z"], [np.sqrt(1.5)])
    assert_allclose(out["amplitude"], [0.75])
    assert_allclose(out["delta_chi2"], [1.5])


def test_orthramp_matches_independent_weighted_refits():
    # A rank-deficient baseline and a residual with a nonzero tangent component.
    jac = np.array([[1, 2], [2, 4], [1, 2], [0, 0]])
    candidates = np.array([[2, 0], [1, -1], [0, 2], [1, 2]])
    sigma = np.array([1.0, 0.5, 2.0, 0.2])
    residual = np.array([0.1, -0.4, 2.0, -0.3])
    out = jax.jit(orthramp)(residual, jac, candidates, sigma)
    j, g, r = jac / sigma[:, None], candidates / sigma[:, None], residual / sigma
    normal = out["normal_responses"]
    assert out["rank"] == 1
    assert_allclose(j.T @ normal, 0, atol=1e-13)
    assert_allclose(j @ out["absorption"] + normal, g, atol=1e-13)
    r0 = r - j @ np.linalg.lstsq(j, r, rcond=None)[0]
    assert_allclose(out["normal_residual"], r0)
    for i, column in enumerate(g.T):
        model = np.column_stack([j, column])
        solution = np.linalg.lstsq(model, r, rcond=None)[0]
        r1 = r - model @ solution
        assert_allclose(out["amplitude"][i], solution[-1])
        assert_allclose(out["delta_chi2"][i], r0 @ r0 - r1 @ r1)


def test_orthramp_nonnegative_rejects_wrong_sign_and_degenerate_candidates():
    g = np.array([1.0, -1.0, 0.0])
    candidates = np.column_stack([g, -2 * g, np.ones(3), np.zeros(3)])
    out = orthramp(g, np.ones((3, 1)), candidates, np.ones(3), nonnegative=True)
    assert_allclose(out["q"], [2, 8, 0, 0])
    assert_allclose(out["z"], [np.sqrt(2), -np.sqrt(2), np.nan, np.nan])
    assert_allclose(out["eta"], [1, 1, 0, np.nan])
    assert_allclose(out["amplitude"], [1, 0, 0, 0])
    assert_allclose(out["delta_chi2"], [2, 0, 0, 0])


@pytest.mark.parametrize(
    "field, value",
    [
        ("residual", [[1], [1]]),
        ("jacobian", [1, 1]),
        ("responses", [1, 1]),
        ("responses", [[1], [np.inf]]),
        ("noise_std", [1, 0]),
    ],
)
def test_orthramp_invalid_inputs(field, value):
    inputs = dict(
        residual=[1, 1], jacobian=[[1], [1]], responses=[[1], [1]], noise_std=[1, 1]
    )
    inputs[field] = value
    with pytest.raises(ValueError, match=field):
        orthramp(**inputs)


def test_orthramp_compare_matches_named_refits():
    amplitude = np.array([1.0, 2.0, 1.0])
    rv = np.array([-1.0, 0.0, 1.0])
    jac = np.column_stack([amplitude, rv])
    residual = amplitude + rv
    responses = np.column_stack([amplitude, -amplitude, rv])
    sigma = np.array([1.0, 2.0, 1.0])

    @jax.jit
    def compare(j):
        return orthramp_compare(
            residual,
            j,
            responses,
            sigma,
            parameter_names=["amplitude", "rv"],
            scenarios={"fixed": [], "absolute": ["rv"], "shape": ["rv", "amplitude"]},
            nonnegative=True,
        )

    results = compare(jac)
    assert results["fixed"]["rank"] == 0
    assert results["fixed"]["absorption"].shape == (0, 3)
    assert_allclose(results["fixed"]["delta_chi2"], [3, 0, 2])
    assert_allclose(results["absolute"]["delta_chi2"], [3, 0, 0])
    assert_allclose(results["shape"]["delta_chi2"], [0, 0, 0])
    for label, columns in [("absolute", [1]), ("shape", [1, 0])]:
        expected = orthramp(
            residual, jac[:, columns], responses, sigma, nonnegative=True
        )
        for key in expected:
            assert_allclose(results[label][key], expected[key], atol=1e-13)


@pytest.mark.parametrize(
    "names, scenarios",
    [
        (["rv"], {"test": ["rv"]}),
        (["rv", "rv"], {"test": ["rv"]}),
        (["rv", "width"], {}),
        (["rv", "width"], {"test": ["missing"]}),
        (["rv", "width"], {"test": ["rv", "rv"]}),
        (["rv", "width"], {"test": "rv"}),
    ],
)
def test_orthramp_compare_rejects_invalid_names(names, scenarios):
    with pytest.raises(ValueError):
        orthramp_compare(
            [1, 2],
            np.eye(2),
            [[1], [1]],
            [1, 1],
            parameter_names=names,
            scenarios=scenarios,
        )


def test_orthramp_gaussian_line_strength():
    # A line of strength 8 with unit prior width is measured as 10 +/- 1.
    out = orthramp_gaussian(
        [2.0],
        np.empty((1, 0)),
        [[1.0, -1.0]],
        [1.0],
        gaussian_modes=[[1.0]],
        nonnegative=True,
    )
    assert_allclose(out["q"], [0.5, 0.5])
    assert_allclose(out["z"], [np.sqrt(2), -np.sqrt(2)])
    assert_allclose(out["amplitude"], [2, 0])
    assert_allclose(out["delta_chi2_data"], [1, 0])
    assert_allclose(out["delta_chi2_prior"], [1, 0])
    assert_allclose(out["delta_objective"], [2, 0])


def test_orthramp_gaussian_matches_correlated_noise_refits():
    residual = np.array([1.0, -2.0, 0.5, 3.0, -0.6])
    jac = np.ones((5, 1))
    modes = np.array([[1, 1], [0, 1], [1, 1], [0, -0.5], [1, 0]])
    mean = np.array([0.5, -0.25])
    responses = np.array([[1, -0.5], [1, 1], [0, 0.25], [-1, 0.8], [0.1, 1]])
    sigma = np.array([0.5, 1.0, 2.0, 1.5, 0.75])
    out = jax.jit(orthramp_gaussian)(
        residual, jac, responses, sigma, gaussian_modes=modes, mode_mean=mean
    )

    # Independently eliminate the Gaussian coefficients using the data covariance.
    y = residual - modes @ mean
    cov = np.diag(sigma**2) + modes @ modes.T

    def refit(design):
        weighted = np.linalg.solve(cov, design)
        coeff = np.linalg.solve(weighted.T @ design, weighted.T @ y)
        r = y - design @ coeff
        shift = modes.T @ np.linalg.solve(cov, r)
        data = (r - modes @ shift) / sigma
        return coeff, data @ data, shift @ shift

    _, data0, prior0 = refit(jac)
    for i, response in enumerate(responses.T):
        coeff, data, prior = refit(np.column_stack([jac, response]))
        assert_allclose(out["amplitude"][i], coeff[-1])
        assert_allclose(out["delta_chi2_data"][i], data0 - data)
        assert_allclose(out["delta_chi2_prior"][i], prior0 - prior)
        assert_allclose(out["delta_objective"][i], data0 + prior0 - data - prior)
    assert np.all(out["delta_chi2_prior"] < 0)


def test_orthramp_gaussian_without_modes_recovers_orthramp():
    args = ([1, -1], [[1], [1]], [[1, 1], [-1, 1]], [1, 2])
    out = orthramp_gaussian(*args, gaussian_modes=np.empty((2, 0)))
    expected = orthramp(*args)
    assert_allclose(out["delta_objective"], expected.pop("delta_chi2"))
    assert_allclose(out["delta_chi2_data"], out["delta_objective"])
    assert_allclose(out["delta_chi2_prior"], 0)
    for key in expected:
        assert_allclose(out[key], expected[key])


@pytest.mark.parametrize(
    "modes, mean, field",
    [
        ([1, 2], None, "gaussian_modes"),
        ([[1]], None, "gaussian_modes"),
        ([[1], [np.nan]], None, "gaussian_modes"),
        ([[1], [1]], [0, 0], "mode_mean"),
        ([[1], [1]], [np.inf], "mode_mean"),
    ],
)
def test_orthramp_gaussian_invalid_inputs(modes, mean, field):
    with pytest.raises(ValueError, match=field):
        orthramp_gaussian(
            [1, 2],
            np.empty((2, 0)),
            [[1], [1]],
            [1, 1],
            gaussian_modes=modes,
            mode_mean=mean,
        )
