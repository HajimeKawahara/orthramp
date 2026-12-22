"""Replay the archived ExoJAX window checks with free and fixed amplitudes.

Run with the path to an ExoJAX checkout at 80a38f4a. No opacities are needed.
Each input is a pair of predictions from fits outside the guarded windows.
"""

import sys
from pathlib import Path

import jax
import numpy as np
from numpy.testing import assert_allclose

from orthramp import condition, evaluate_amplitude, factorize, fixed_distance, orthramp


def compare(obs, prediction, center, width):
    wave, flux, sigma = obs
    x, base, extended, rv = prediction[abs(prediction[:, 0] - center) <= width / 2].T
    i = np.searchsorted(wave, x)
    np.testing.assert_array_equal(wave[i], x)
    t = (x - x.mean()) / np.ptp(x)
    continuum = np.column_stack([base, base * t, base * t**2])
    responses = np.column_stack([extended - base, rv])
    out = orthramp(flux[i] - base, continuum, responses, sigma[i])
    g, r = out["normal_responses"], out["normal_residual"]
    c = condition(g[:, :1], g[:, 1:], residual=r)
    fit = evaluate_amplitude(c["score"], c["q"], fixed=1)

    # Compare the one-competitor calculation in nh_shape.py on the same arrays.
    a, b = np.asarray(g).T
    unique = a - b * (a @ b) / (b @ b)
    old = unique @ (2 * np.asarray(r) - unique)
    assert_allclose(c["q"], unique @ unique, rtol=1e-10)
    assert_allclose(fit["gain_fixed"], old, rtol=1e-10, atol=1e-10)
    op = factorize(np.column_stack([continuum, rv]), sigma[i])
    assert_allclose(fixed_distance(op, extended, base), c["q"], rtol=1e-10)
    return [
        v[0]
        for v in (
            c["q"],
            c["retained"],
            fit["a_free"],
            fit["gain_free"],
            fit["gain_fixed"],
            fit["loss_fixed"],
        )
    ]


def main(root):
    jax.config.update("jax_enable_x64", True)
    evidence = root / "mceg/evidence/orthramp"
    obs = np.loadtxt(
        root / "examples/luhman16b_spectra.csv", delimiter=",", skiprows=1
    ).T
    obs[0] = np.round(obs[0] * 1e4, 3)
    windows = np.genfromtxt(
        evidence / "diagnostic_windows.csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8",
    )
    print("gas,center_A,width_A,q,retained,a_free,gain_free,gain_fixed,loss_fixed")
    with np.load(evidence / "window_models.npz") as spectra:
        for row in windows:
            gas, center = row["gas"], row["center_A"]
            for width in (8, 10, 12):
                values = compare(obs, spectra[f"{gas}_predictions"], center, width)
                assert_allclose(values[4], row[f"gain_{width}A"], atol=1e-4, rtol=0)
                print(gas, center, width, *(f"{v:.8f}" for v in values), sep=",")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
