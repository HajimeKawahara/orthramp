# OrthRAMP

**Orthogonal Residual Analysis for Model Proposals** ranks additions to a fitted
model. It estimates how much each addition would reduce χ² if the existing
parameters could readjust. A feature that the baseline can already reproduce
gets zero improvement.

OrthRAMP accepts arrays from any forward model. The scoring functions use JAX.
Window selection uses NumPy. Python 3.10 or later is required.

## Install

Install [OrthRAMP from PyPI](https://pypi.org/project/orthramp/) with

```sh
python -m pip install orthramp
```

## Rank two proposals

A three-pixel spectrum has a dip in the middle. The baseline can change its
level and slope. We try an absorption line and a constant offset separately.

```python
import jax
import numpy as np
from orthramp import orthramp

jax.config.update("jax_enable_x64", True)
residual = np.array([0.5, -1.0, 0.5])  # observed minus predicted
jacobian = np.array([[1, -1], [1, 0], [1, 1]])
responses = np.array([[-1, 1], [-3, 1], [-1, 1]])
result = orthramp(residual, jacobian, responses, np.ones(3), nonnegative=True)

np.testing.assert_allclose(result["amplitude"], [0.75, 0.0])
np.testing.assert_allclose(result["delta_chi2"], [1.5, 0.0])
```

The line explains the dip at amplitude 0.75. The offset duplicates the
baseline level, so it adds no information. For a longer spectrum,
[the line search example](https://github.com/HajimeKawahara/orthramp/blob/main/examples/line_search.py) also selects two wavelength
windows without using the observed residual to choose them.

## Test a predicted strength

To test the line above at its predicted strength, keep the signed score
even if the search constrained the amplitude to be nonnegative.

```python
from orthramp import evaluate_amplitude

fit = evaluate_amplitude(result["score"], result["q"], fixed=1, lower=0)
np.testing.assert_allclose(fit["gain_fixed"], [4 / 3, 0])
np.testing.assert_allclose(fit["loss_fixed"], [1 / 6, 0])
```

The loss measures the cost of fixing the amplitude relative to a free fit.
Use `lower` and/or `upper` to obtain a bounded fit as well. A fixed gain or
a bounded gain can be negative when zero is excluded. If `resolved` is false,
the new estimates are NaN and gains are zero.

## Use your own model

Evaluate all derivatives at the same reference point, including instrumental
response and binning. For a nonlinear model, refit promising additions and
check their predictions on held-out data. The local ranking alone cannot
establish detection significance.

| Argument | Shape | Meaning |
| --- | --- | --- |
| `residual` | `(nobs,)` | Observations minus baseline predictions |
| `jacobian` | `(nobs, npar)` | One derivative per free baseline parameter. Use zero columns for a fixed baseline |
| `responses` | `(nobs, ncand)` | One derivative per candidate at zero amplitude |
| `noise_std` | `(nobs,)` | Fixed positive standard deviations for independent errors |

For fixed correlated errors, whiten the residual, Jacobian and responses with
the same factor and pass ones for `noise_std`. Use double precision for large
or ill-conditioned fits.

After whitening, OrthRAMP removes the span of the baseline Jacobian from the
residual and each response using a thin SVD. Write the projected vectors
as `r` and `g`. The score is `S = g @ r` and the information is `q = g @ g`.
For `q > 0` the amplitude is `a = S / q`, clipped at zero when
`nonnegative=True`. The predicted gain is `a * (2*S - a*q)`. A response with
no numerically resolved component left gets zero amplitude and gain.

| Function | Use |
| --- | --- |
| [`orthramp`](https://github.com/HajimeKawahara/orthramp/blob/main/src/orthramp/core.py) | Rank columns by decreasing `delta_chi2`. Results stay in input order. |
| [`orthramp_compare`](https://github.com/HajimeKawahara/orthramp/blob/main/src/orthramp/core.py) | Compare named subsets of free baseline parameters at a shared reference point. |
| [`orthramp_gaussian`](https://github.com/HajimeKawahara/orthramp/blob/main/src/orthramp/core.py) | Include Gaussian baseline constraints. Inspect `delta_objective` and the separate data and prior contributions. |
| [`select_orthramp_windows`](https://github.com/HajimeKawahara/orthramp/blob/main/src/orthramp/windows.py) | Select disjoint windows from one column of `normal_responses`, with optional guards, gap checks and local nuisance modes. |

To split a Gaussian objective at a specified strength, call
`gaussian_gain(result, amplitude=1, ndata=len(residual))` on the result of
`orthramp_gaussian`. Keep all prior rows. If you project out more free modes,
update both the residual and responses before splitting. The two signed
contributions sum to the objective gain and may have opposite signs.

Import these functions directly from `orthramp`. The original name
`normal_space_diagnostics` is an alias for `orthramp`.

## Separate two blended lines

For two proposed lines, first score both against the same baseline. Then let
line 2 adjust freely on both sides of the comparison.

```python
import numpy as np
from orthramp import condition, orthramp

lines = [[2, -3], [9.6, 10], [2.8, 0]]
out = orthramp([7, 5, 1], [[1], [0], [0]], lines, np.ones(3))
G = out["normal_responses"]
c = condition(G[:, :1], G[:, 1:], residual=out["normal_residual"])
np.testing.assert_allclose(c["q"], [7.84])
np.testing.assert_allclose(c["score"], [2.8])
```

Here `c["q"]` measures the information unique to line 1 and `c["retained"]`
is its fraction of the original projected power. Use the updated `score` with
this new `q`. Omit the residual to study the design alone. With one competitor
`rho` gives the signed cosine. With several, the full span is removed at once.
Competitor amplitudes are unrestricted.

## Propagate errors into spectral bins

For a linear fit with a fixed design and independent unit-variance errors,
put each bin's weights in a row of `W`. Set `op = factorize(design, np.ones(len(design)))`
and compute `H = op.apply(W.T)`. The binned residuals have covariance `H.T @ H`.

After fitting one continuum level in the
[five-pixel example](https://github.com/HajimeKawahara/orthramp/blob/main/examples/projected_bins.py),
the two disjoint bin means each have variance 0.3. Their covariance is −0.2,
so their difference has variance 1.0. Ignoring the covariance would give 0.6.

## Predict held-out pixels

Can the surrounding spectrum predict a line? For a fixed linear baseline
with free coefficients and known Gaussian noise, give each held-out pixel
a unit offset column. Whiten these columns with the residual and design.
With `nonnegative=False`, `amplitude` is the observed minus predicted value
when that pixel alone is omitted. Then `1/q` is its predictive variance and
`delta_chi2` is its squared standardized error.

To omit the pixels together, let H be their `normal_responses` and solve
(HᵀH)e = `score`. The prediction error e has covariance (HᵀH)⁻¹.
The [four-pixel example](https://github.com/HajimeKawahara/orthramp/blob/main/examples/deleted_blocks.py)
gives a joint χ² of 5.1667. Adding the two individual scores gives 4.6190
because each individual prediction uses the other pixel. Compare joint
log densities only for the same pixels and units.

For many blocks, reuse `op = factorize(design, cholesky=lower)` on the
original, unwhitened inputs. Compute `r = op.apply(residual)` once.
For each block use `H = op.apply(offsets)` and `score = H.T @ r`.

The retained pixels must still constrain the baseline. Check conditioning
before solving, even when every individual response is resolved. Choosing
the block after inspecting the data requires separate calibration.

## What did binning hide?

Suppose the bin means are exactly `B @ y` from the same spectrum `y` with
known Gaussian noise covariance `C`. Use
`op = factorize(C @ B.T, cholesky=np.linalg.cholesky(C))` for both fixed
predictions. The squared norm of `op.apply(y - model)` is the part of χ²
left after accounting for the bin means.

In the [transit depth example](https://github.com/HajimeKawahara/orthramp/blob/main/examples/conditional_spectra.py),
the bin means favor a flat spectrum over a narrow line. The log likelihood
ratio for the line is −1.0667 from the bins. The conditional term adds
+3.7333, recovering the full +2.6667 without counting the bins twice.

If you mask pixels before binning, build `B` and `C` on the retained grid.
Dropping a pixel that already contributed to a reported mean requires a
separate conditional calculation.

## Run the tests and examples

From a checkout, run

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python examples/line_search.py
python examples/projected_bins.py
python examples/deleted_blocks.py
python examples/conditional_spectra.py
```

## Compare fixed spectra before observing

Build one projection per Jacobian, mask and noise model. The squared distance
uses the difference of two complete predictions at their specified strengths.

```python
from orthramp import factorize, fixed_distance

op = factorize([[1], [0], [0]], [1, 1, 1])
m1, m2 = [2, 9.6, 2.8], [-3, 10, 0]
d2 = fixed_distance(op, m1, m2)  # 8
v = op.apply(m1) - op.apply(m2)
gradient = op.adjoint(v)  # derivative of d2 / 2 with respect to m1
```

Pass a fixed Boolean `mask` to select pixels. For correlated errors use
`factorize(J, mask=mask, cholesky=L)`, where `L` is the lower Cholesky
factor of the covariance **after** selection. The adjoint restores the
original pixel order and fills excluded pixels with zeros. Recompute the
projection on the union of windows if they share calibration or noise.

## Trace a fitted amplitude back to pixels

For a resolved response `g = op.apply(s)` and `q = g @ g`, the pixel
derivatives of the unrestricted amplitude are `weights = op.adjoint(g / q)`.
Hold the operator and response fixed. In the three-pixel example above,
the weights are `[0.25, -0.5, 0.25]`. A uniform flux offset cancels.

If a physical model supplies the simulated data, pass these weights to
its JAX pullback. Use their negative if the model supplies the baseline
subtracted from the data. The [optical depth test](https://github.com/HajimeKawahara/orthramp/blob/main/tests/test_adjoint.py)
checks the result against an analytic derivative after pixel integration.

## Reproduce the numerical checks

The [MCEG record](https://github.com/HajimeKawahara/orthramp/blob/main/mceg/contracts/orthramp.profile.yaml) links the equations
to code, direct refits of 100 augmented systems and [18 Luhman 16B
comparisons](https://github.com/HajimeKawahara/orthramp/blob/main/mceg/evidence/luhman16b.csv). At 23,203 Å the 10 Å window gains
6.05 when the NH₃ response can rescale and loses 20.50 at the predicted
strength. The spectrum informed the candidate search. Molecular attribution
remains open.

To replay the window calculation, pass a checkout of
[ExoJAX at 80a38f4a](https://github.com/HajimeKawahara/exojax/tree/80a38f4afe2a331cf47dc7ca7112d23a61882d61)
to `python examples/luhman16b.py PATH_TO_EXOJAX`. It reads saved predictions
and pixel errors, with no radiative transfer or line database download.

The optional reader is pinned to the GitHub revision used for this record.
After installing the OrthRAMP wheel built from this checkout, run

```sh
python -m pip install "mceg @ git+https://github.com/HajimeKawahara/mceg.git@3213439c891a0281f2888c3f01148f58172088a7"
mceg explain --package orthramp
```

From a checkout or unpacked source distribution, inspect the catalog and
verify the recorded inputs and results with the same reader.

```sh
mceg explain --catalog mceg/index.json
mceg check mceg/contracts/orthramp.profile.yaml --assessment numerical --root . --no-trial-guidance
mceg check mceg/contracts/orthramp.profile.yaml --assessment adjoint --root . --no-trial-guidance
mceg check mceg/contracts/orthramp.profile.yaml --assessment replay --root . --no-trial-guidance
python tools/verify_trial.py
```

The [CPU test records](https://github.com/HajimeKawahara/orthramp/tree/main/mceg/evidence/cpu-tests/) preserve the original
MCEG run. The verifier reconstructs the trial store in a temporary
directory and checks the files without rerunning the tests.

## Origin

OrthRAMP was extracted from [ExoJAX at 80a38f4a](https://github.com/HajimeKawahara/exojax/tree/80a38f4afe2a331cf47dc7ca7112d23a61882d61)
under the [MIT license](https://github.com/HajimeKawahara/orthramp/blob/main/LICENSE). ExoJAX hosts the
[Luhman 16B worked example](https://github.com/HajimeKawahara/exojax/blob/develop/examples/luh16_orthramp.md)
and its [recorded spectra and checks](https://github.com/HajimeKawahara/exojax/tree/80a38f4afe2a331cf47dc7ca7112d23a61882d61/mceg/evidence/orthramp).
The standalone package and tests run without ExoJAX or any spectral databases.
