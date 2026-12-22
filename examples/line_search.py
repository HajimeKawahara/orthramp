"""Recover a weak pair of lines after allowing the continuum to move."""

import jax
import numpy as np

from orthramp import orthramp, select_orthramp_windows


def main():
    jax.config.update("jax_enable_x64", True)
    wave = np.linspace(500, 510, 501)  # nm
    slope = (wave - 505) / 5
    baseline = np.ones_like(wave)
    jacobian = np.column_stack([baseline, slope])

    def line(center):
        return -np.exp(-0.5 * ((wave - center) / 0.1) ** 2)

    # Each column is a separate proposal for a positive absorber strength.
    pair = line(503) + 0.6 * line(507)
    responses = np.column_stack([pair, line(505), baseline])
    names = ["line pair", "single line", "continuum offset"]
    sigma = np.full_like(wave, 0.01)
    flux = baseline + 0.02 - 0.01 * slope + 0.08 * pair
    result = orthramp(flux - baseline, jacobian, responses, sigma, nonnegative=True)
    for i in np.argsort(-np.asarray(result["delta_chi2"]), kind="stable"):
        print(
            f"{names[i]:18}  amplitude {result['amplitude'][i]:.3f}"
            f"  predicted chi-square reduction {result['delta_chi2'][i]:.2f}"
        )

    # Choose informative windows for the pair using only its response and errors.
    centers, _ = select_orthramp_windows(
        wave,
        result["normal_responses"][:, 0],
        [503, 505, 507],
        half_width=0.5,
        guard=0.2,
        count=2,
        nuisance=jacobian / sigma[:, None],
    )
    print("Selected centers (nm)", centers)
    np.testing.assert_allclose(result["amplitude"], [0.08, 0.0, 0.0], atol=1e-12)
    np.testing.assert_array_equal(centers, [503, 507])


if __name__ == "__main__":
    main()
