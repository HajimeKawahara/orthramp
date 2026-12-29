"""Predict two pixels separately and together from one OrthRAMP fit.

Based on the universal kriging deletion identity used in exodepot
https://github.com/HajimeKawahara/exodepot/tree/a5150bf4f10d727849935f71e77dd5adcd258d70/methods/deleted_blocks
"""

import jax
import numpy as np

from orthramp import orthramp


def joint_prediction(fit, responses):
    """Hold out all pixels represented by the whitened offset columns together."""
    h = np.asarray(fit["normal_responses"])
    precision = h.T @ h
    # Require each direction to retain more than 1e-10 of the information
    # it would have if the continuum were known.
    known = responses.T @ responses
    if np.linalg.eigvalsh(precision - 1e-10 * known)[0] <= 0:
        raise ValueError("The retained pixels cannot constrain this prediction.")
    score = np.asarray(fit["score"])
    error = np.linalg.solve(precision, score)
    covariance = np.linalg.solve(precision, np.eye(len(score)))
    chi2 = error @ score
    logdet = np.linalg.slogdet(precision)[1]
    logpdf = 0.5 * (logdet - len(score) * np.log(2 * np.pi) - chi2)
    return error, covariance, chi2, logpdf


def main():
    jax.config.update("jax_enable_x64", True)
    y = np.array([1.0, 1.0, 2.0, 5.0])
    design = np.ones((4, 1))  # Unknown continuum level.
    # Independent pairs (0, 1) and (2, 3), each with correlation 1/2.
    noise = np.kron(np.eye(2), [[1.0, 0.5], [0.5, 1.0]])
    lower = np.linalg.cholesky(noise)

    # Give each held-out pixel a free signed offset in detector units.
    # Whiten these columns along with the data and continuum.
    pixels = [1, 2]
    offsets = np.zeros((len(y), len(pixels)))
    offsets[pixels] = np.eye(len(pixels))
    responses = np.linalg.solve(lower, offsets)
    fit = orthramp(
        np.linalg.solve(lower, y),
        np.linalg.solve(lower, design),
        responses,
        np.ones_like(y),
    )

    error, covariance, chi2, logpdf = joint_prediction(fit, responses)

    # Independent check. The two retained endpoints estimate the level.
    # Each predicts half its deviation from that level in its neighbor.
    endpoints = y[[0, 3]]
    prediction = (endpoints + endpoints.mean()) / 2
    np.testing.assert_allclose(y[pixels] - error, prediction, rtol=1e-12)
    # Conditional noise has variance 3/4. The shared level adds (1/2)^2 / 2.
    np.testing.assert_allclose(covariance, 0.75 * np.eye(2) + 0.125, rtol=1e-12)
    np.testing.assert_allclose(chi2, 31 / 6, rtol=1e-12)
    expected = -0.5 * (31 / 6 + np.log(0.75)) - np.log(2 * np.pi)
    np.testing.assert_allclose(logpdf, expected, rtol=1e-12)

    # Each individual fit keeps the other pixel in the training set.
    np.testing.assert_allclose(fit["amplitude"], [-5 / 7, -13 / 7], rtol=1e-12)
    np.testing.assert_allclose(1 / fit["q"], [6 / 7, 6 / 7], rtol=1e-12)
    separate = float(fit["delta_chi2"].sum())
    np.testing.assert_allclose(separate, 97 / 21, rtol=1e-12)
    print("Predicted pixels", y[pixels] - error)
    print("Prediction error covariance\n", covariance)
    print(f"Joint chi-square {chi2:.4f}, sum of individual scores {separate:.4f}")
    print(f"Joint log density {logpdf:.4f}")


if __name__ == "__main__":
    main()
