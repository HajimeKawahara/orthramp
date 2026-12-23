"""Trace a fitted line amplitude from three pixels to an optical depth."""

import jax
import jax.numpy as jnp
from numpy.testing import assert_allclose

from orthramp import factorize


def test_pixel_weights_and_optical_depth():
    # Fit a continuum level and slope, keeping the line response at zero depth.
    op = factorize([[1.0, -1], [1, 0], [1, 1]], jnp.ones(3))
    response = jnp.array([-1.0, -3, -1])
    g = op.apply(response)
    q = g @ g
    weights = op.adjoint(g / q)
    assert_allclose(weights, [0.25, -0.5, 0.25], rtol=1e-12)

    def amplitude(data):
        return g @ op.apply(data - 1) / q

    def detector(tau):
        profile = jnp.array([0.0, 2, 2, 4, 2, 0])
        flux = jnp.exp(-tau * profile)
        return flux.reshape(3, 2).mean(axis=1)

    assert_allclose(jax.jacfwd(detector)(0.0), response, rtol=1e-12)
    tau = 0.2
    data, pullback = jax.vjp(detector, tau)
    assert_allclose(jax.grad(amplitude)(data), weights, rtol=1e-12)
    assert_allclose(amplitude(data), (1 - jnp.exp(-4 * tau)) / 4, rtol=1e-12)
    (sensitivity,) = pullback(weights)
    assert_allclose(sensitivity, jnp.exp(-4 * tau), rtol=1e-12)
    assert_allclose(
        jax.grad(lambda t: amplitude(detector(t)))(tau), sensitivity, rtol=1e-12
    )
