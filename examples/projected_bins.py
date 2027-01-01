"""How does fitting a continuum correlate disjoint spectral bins?

Adapted from the bin covariance calculation in exodepot
https://github.com/HajimeKawahara/exodepot/tree/6409040b3a50c3e2363d4c92a4b259788877340f/methods/projected_bins
"""

import jax
import numpy as np

from orthramp import factorize


def main():
    jax.config.update("jax_enable_x64", True)
    # Fit a constant to five pixels with independent unit-variance errors.
    op = factorize(np.ones((5, 1)), noise_std=np.ones(5))
    # Average the two outer pairs. The center pixel enters only the fit.
    weights = np.array([[1, 1, 0, 0, 0], [0, 0, 0, 1, 1]]) / 2
    h = op.apply(weights.T)
    cov = h.T @ h

    # Subtracting the fitted mean removes 1/5 from every covariance entry.
    np.testing.assert_allclose(cov, [[0.3, -0.2], [-0.2, 0.3]], rtol=1e-12)
    print("Covariance of the two residual means\n", cov)


if __name__ == "__main__":
    main()
