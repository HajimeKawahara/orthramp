"""What do the original pixels add once we know their bin means?

Adapted from the conditional spectra calculation in exodepot
https://github.com/HajimeKawahara/exodepot/tree/7735bdf87a6ff2d074e852db8ea106d1ba49a814/methods/conditional_spectra
"""

import jax
import numpy as np

from orthramp import factorize


def log_ratio(y, line, cov):
    """Gaussian log likelihood of a fixed line relative to a flat zero model."""
    return line @ np.linalg.solve(cov, y - 0.5 * line)


def main():
    jax.config.update("jax_enable_x64", True)
    # Transit depths relative to a fixed continuum in units of pixel noise.
    y = np.array([-2.0, 2.0, 0.0, 0.0])
    line = np.array([0.0, 2.0, 0.0, 0.0])
    bins = np.array([[1, 1, 0, 0], [0, 0, 1, 1]]) / 2
    cov = np.eye(4)
    cov[1, 2] = cov[2, 1] = 0.5  # Correlation across the bin boundary.
    binned = log_ratio(bins @ y, bins @ line, bins @ cov @ bins.T)

    # If C = L @ L.T, whitening C @ B.T gives the bin directions (B @ L).T.
    op = factorize(cov @ bins.T, cholesky=np.linalg.cholesky(cov))
    r_flat = op.apply(y)
    r_line = op.apply(y - line)
    extra = float((r_flat @ r_flat - r_line @ r_line) / 2)

    native = log_ratio(y, line, cov)
    np.testing.assert_allclose([binned, extra], [-16 / 15, 56 / 15], rtol=1e-12)
    np.testing.assert_allclose(binned + extra, native, rtol=1e-12)
    print("Log likelihood ratio of the line to the flat spectrum")
    print(f"Bins {binned:.4f}, conditional {extra:.4f}, native {native:.4f}")


if __name__ == "__main__":
    main()
