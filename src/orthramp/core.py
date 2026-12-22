"""Rank model extensions by projecting residuals and responses off baseline modes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

__all__ = [
    "orthramp",
    "condition",
    "orthramp_compare",
    "orthramp_gaussian",
    "gaussian_gain",
    "normal_space_diagnostics",
]


def _check_inputs(**arrays):
    for name, value in arrays.items():
        if jnp.issubdtype(value.dtype, jnp.complexfloating):
            raise ValueError(f"{name} must be real.")
        if not isinstance(value, Tracer):
            concrete = np.asarray(value)
            if not np.all(np.isfinite(concrete)):
                raise ValueError(f"{name} must be finite.")
            if name == "noise_std" and np.any(concrete <= 0):
                raise ValueError(f"{name} must be strictly positive.")


def orthramp(residual, jacobian, responses, noise_std, *, nonnegative: bool = False):
    """Predict the chi-square improvement from each proposed model extension.

    OrthRAMP (Orthogonal Residual Analysis for Model Proposals) projects
    the whitened residual and candidate responses onto the normal space
    of the fitted model. Rank candidates by decreasing ``delta_chi2``.

    Each column is a separate proposed addition to the same baseline. Include
    the observation operator in both derivatives. Existing parameters are
    locally unconstrained. See ``orthramp_gaussian`` for Gaussian constraints
    on baseline parameters. For fixed correlated noise, prewhiten all three
    inputs with the same factor and pass unit standard deviations.

    The thin SVD discards singular values below a relative tolerance of
    10 * max(nobs, npar) * machine epsilon. The same tolerance applies to
    each normal response relative to its unprojected norm. Use float64 and
    physically scaled parameter coordinates for large or ill-conditioned fits.

    Args:
        residual: Data minus baseline prediction, shape (nobs,).
        jacobian: Derivatives of the free baseline parameters, shape (nobs, npar).
            Use shape (nobs, 0) for a fixed baseline. See ``orthramp_compare``
            to compare several choices of free parameters.
        responses: Derivatives at zero candidate amplitude, shape (nobs, ncand).
        noise_std: Fixed positive independent standard deviations, shape (nobs,).
        nonnegative: Constrain each new amplitude to be nonnegative.

    Returns:
        A dict with numerical rank, whitened normal residual and responses,
        and absorption coefficients (J+ G in whitened coordinates). Per column,
        q is the efficient information, score is the profile likelihood slope,
        eta is the fraction of response power in the normal space, z is the
        signed standardized score, and amplitude and delta_chi2 give the local
        optimum and improvement. A numerically tangent candidate has zero
        improvement and amplitude by convention, with undefined z (NaN).
        A zero response also has undefined eta (NaN).
    """
    r, j, g = _whiten_orthramp(residual, jacobian, responses, noise_std)
    return _project_orthramp(r, j, g, nonnegative)


def _whiten_orthramp(residual, jacobian, responses, noise_std):
    residual, jacobian, responses, noise_std = map(
        jnp.asarray, (residual, jacobian, responses, noise_std)
    )
    if jacobian.ndim != 2 or not jacobian.shape[0]:
        raise ValueError("jacobian must have shape (nobs, npar) with nobs > 0.")
    nobs = jacobian.shape[0]
    if residual.shape != (nobs,) or noise_std.shape != (nobs,):
        raise ValueError("residual and noise_std must have shape (nobs,).")
    if responses.ndim != 2 or responses.shape[0] != nobs or not responses.shape[1]:
        raise ValueError("responses must have nonempty shape (nobs, ncand).")
    _check_inputs(
        residual=residual, jacobian=jacobian, responses=responses, noise_std=noise_std
    )
    r = residual / noise_std
    j = jacobian / noise_std[:, None]
    g = responses / noise_std[:, None]
    return r, j, g


def _decompose(j):
    # Mask discarded modes to keep static shapes under jit. Never form I - J J+.
    u, s, vt = jnp.linalg.svd(j, full_matrices=False)
    tol = 10 * max(j.shape) * jnp.finfo(s.dtype).eps
    keep = s > tol * s.max(initial=0)
    return u * keep, s, vt, keep, tol


def _remove(basis, x):
    return x - basis @ (basis.T @ x)


def _resolve(g, normal, tol):
    # Reject projection roundoff relative to each candidate's own scale.
    power = jnp.sum(g**2, axis=0)
    q = jnp.sum(normal**2, axis=0)
    resolved = q > tol**2 * power
    return jnp.where(resolved, normal, 0), jnp.where(resolved, q, 0), power, resolved


def _project_orthramp(r, j, g, nonnegative):
    basis, s, vt, keep, tol = _decompose(j)
    coordinates = basis.T @ g
    normal, q, power, resolved = _resolve(g, g - basis @ coordinates, tol)
    r_perp = _remove(basis, r)
    b = vt.T @ (coordinates / jnp.where(keep, s, 1)[:, None])
    score = normal.T @ r_perp
    safe_q = jnp.where(resolved, q, 1)
    allowed_score = jnp.where(nonnegative, jnp.maximum(score, 0), score)
    amplitude = allowed_score / safe_q
    return {
        "rank": keep.sum(),
        "normal_residual": r_perp,
        "normal_responses": normal,
        "absorption": b,
        "q": q,
        "score": score,
        "eta": jnp.where(power > 0, q / power, jnp.nan),
        "z": jnp.where(resolved, score / jnp.sqrt(safe_q), jnp.nan),
        "amplitude": amplitude,
        "delta_chi2": amplitude * allowed_score,
    }


# Preserve the original public import for existing analyses.
normal_space_diagnostics = orthramp


def condition(targets, competitors, *, residual=None):
    """Remove a common span of freely adjustable competitors from each target.

    Supply two column matrices in the same whitened, projected coordinates
    (including any prior rows). Each target is tested separately. Competitor
    coefficients can have either sign. Use zero columns for no competition.

    Return the competitor rank, normal responses, remaining information q,
    resolved flags and retained fraction relative to the input target power
    (NaN for a zero target). For one competitor, rho is the signed cosine
    before conditioning, undefined if either vector vanishes. A residual
    vector also gives the normal residual and the conditional score.
    """
    x, b = map(jnp.asarray, (targets, competitors))
    if x.ndim != 2 or not x.size:
        raise ValueError("targets must have nonempty shape (nobs, ntargets).")
    if b.ndim != 2 or b.shape[0] != x.shape[0]:
        raise ValueError("competitors must have shape (nobs, ncompetitors).")
    _check_inputs(targets=x, competitors=b)
    dtype = jnp.result_type(x, b, 1.0)
    x, b = x.astype(dtype), b.astype(dtype)
    basis, _, _, keep, tol = _decompose(b)
    normal, q, power, resolved = _resolve(x, _remove(basis, x), tol)
    result = {
        "rank": keep.sum(),
        "normal_responses": normal,
        "q": q,
        "resolved": resolved,
        "retained": q / jnp.where(power > 0, power, jnp.nan),
    }
    if b.shape[1] == 1:
        norm = jnp.sqrt(power) * jnp.linalg.norm(b[:, 0])
        result["rho"] = (x.T @ b[:, 0]) / jnp.where(norm > 0, norm, jnp.nan)
    if residual is not None:
        r = jnp.asarray(residual)
        if r.shape != (x.shape[0],):
            raise ValueError("residual must have shape (nobs,).")
        _check_inputs(residual=r)
        result["normal_residual"] = _remove(basis, r)
        result["score"] = normal.T @ result["normal_residual"]
    return result


def orthramp_compare(
    residual,
    jacobian,
    responses,
    noise_std,
    *,
    parameter_names: Sequence[str],
    scenarios: Mapping[str, Sequence[str]],
    nonnegative: bool = False,
):
    """Compare OrthRAMP proposals under different choices of free parameters.

    Give each Jacobian column a unique name in ``parameter_names``. Each
    scenario lists the parameters allowed to adjust. Omitted parameters
    stay fixed and an empty list fixes the entire baseline.

    For example, with ``parameter_names=["amplitude", "rv"]``, use
    ``scenarios={"absolute": ["rv"], "shape": ["rv", "amplitude"]}``.
    The result maps each scenario to its ``orthramp`` result, with rows of
    ``absorption`` in the order listed for that scenario.

    All scenarios share one reference state. If a baseline refit changes
    that state, recompute the residual, Jacobian and candidate responses
    and call ``orthramp`` separately for that fit.
    """

    def check_names(names, field):
        if (
            isinstance(names, str)
            or not isinstance(names, Sequence)
            or any(not isinstance(name, str) or not name.strip() for name in names)
        ):
            raise ValueError(f"{field} must be a sequence of nonempty names.")
        if len(set(names)) != len(names):
            raise ValueError(f"{field} contains duplicate parameter names.")

    check_names(parameter_names, "parameter_names")
    jacobian = jnp.asarray(jacobian)
    if jacobian.ndim != 2 or jacobian.shape[1] != len(parameter_names):
        raise ValueError("parameter_names must contain one name per Jacobian column.")
    if not isinstance(scenarios, Mapping) or not scenarios:
        raise ValueError("scenarios must be a nonempty mapping.")

    index = {name: i for i, name in enumerate(parameter_names)}
    results = {}
    for label, free in scenarios.items():
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Scenario labels must be nonempty strings.")
        check_names(free, f"Scenario {label!r}")
        try:
            columns = [index[name] for name in free]
        except KeyError as exc:
            raise ValueError(f"Unknown parameter {exc} in scenario {label!r}.") from exc
        results[label] = orthramp(
            residual,
            jacobian[:, columns],
            responses,
            noise_std,
            nonnegative=nonnegative,
        )
    return results


def orthramp_gaussian(
    residual,
    jacobian,
    responses,
    noise_std,
    *,
    gaussian_modes,
    mode_mean=None,
    nonnegative: bool = False,
):
    """Score each proposal after fitting free and Gaussian baseline parameters.

    The baseline can change by ``jacobian @ x + gaussian_modes @ u``. The
    coefficients x are free and u has mean ``mode_mean`` and unit covariance.
    For each response g, fit both sets at amplitude zero and again with a
    free candidate amplitude a. The objective is the sum of squared terms
    ``(residual - jacobian @ x - gaussian_modes @ u - a*g) / noise_std``
    and ``u - mode_mean``.

    Args:
        residual: Data minus the reference prediction, shape (nobs,).
        jacobian: Free baseline derivatives only, shape (nobs, nfree).
            Use (nobs, 0) when all adjustments have Gaussian priors.
        responses: Candidate derivatives, shape (nobs, ncand).
        noise_std: Positive observation standard deviations, shape (nobs,).
        gaussian_modes: Baseline responses per standard deviation before
            noise weighting, shape (nobs, nmodes). Use ``J * prior_std``
            for independent parameters or ``J @ L`` for covariance
            ``L @ L.T``. The factor L may be rectangular.
        mode_mean: Prior mean relative to the reference in standardized
            mode coordinates, shape (nmodes,). Defaults to zero.
        nonnegative: Constrain each new amplitude to be nonnegative.

    Returns:
        The ``orthramp`` diagnostics with ``delta_chi2`` renamed to
        ``delta_objective``. Its two signed parts are ``delta_chi2_data``
        and ``delta_chi2_prior``. Positive values indicate a decrease.
        Projection diagnostics use the augmented space. The final nmodes
        rows of the normal residual and responses are prior rows. Rows of
        ``absorption`` follow the free parameters, then the Gaussian modes.
    """
    r, j, g = _whiten_orthramp(residual, jacobian, responses, noise_std)
    modes = jnp.asarray(gaussian_modes)
    if modes.ndim != 2 or modes.shape[0] != r.size:
        raise ValueError("gaussian_modes must have shape (nobs, nmodes).")
    n = modes.shape[1]
    mean = jnp.zeros(n, dtype=r.dtype) if mode_mean is None else jnp.asarray(mode_mean)
    if mean.shape != (n,):
        raise ValueError("mode_mean must have shape (nmodes,).")
    _check_inputs(gaussian_modes=modes, mode_mean=mean)

    # Each extra row contributes (mean_i - u_i)^2 to the objective.
    modes = modes / jnp.asarray(noise_std)[:, None]
    design = jnp.block(
        [
            [j, modes],
            [jnp.zeros((n, j.shape[1]), j.dtype), jnp.eye(n, dtype=modes.dtype)],
        ]
    )
    result = _project_orthramp(
        jnp.concatenate([r, mean]), design, jnp.pad(g, ((0, n), (0, 0))), nonnegative
    )
    data, prior = _split_gain(result, result["amplitude"], r.size)
    result["delta_chi2_data"] = data
    result["delta_chi2_prior"] = prior
    result["delta_objective"] = result.pop("delta_chi2")
    return result


def _split_gain(result, amplitude, ndata):
    # Difference of squares without subtracting two large residual norms.
    change = result["normal_responses"] * amplitude
    gain = change * (2 * result["normal_residual"][:, None] - change)
    return gain[:ndata].sum(axis=0), gain[ndata:].sum(axis=0)


def gaussian_gain(result, amplitude, *, ndata):
    """Split the gain at specified amplitudes into signed data and prior terms.

    Pass the projected arrays from orthramp_gaussian in result. If free
    competitors were removed, use the resulting normal_residual AND
    normal_responses, including the final prior rows. Supply a scalar
    amplitude or one value per column. The number of data rows ndata must
    be static under JIT. Positive values indicate a decrease in the term.
    """
    r, g = result["normal_residual"], result["normal_responses"]
    if r.ndim != 1 or g.ndim != 2 or g.shape[0] != r.size:
        raise ValueError("Projected residual and responses must share the same rows.")
    if not isinstance(ndata, (int, np.integer)) or not 0 < ndata <= r.size:
        raise ValueError("ndata must be a positive integer within the projected rows.")
    amplitude = jnp.asarray(amplitude)
    _check_inputs(amplitude=amplitude)
    amplitude = jnp.broadcast_to(amplitude, (g.shape[1],))
    data, prior = _split_gain(result, amplitude, ndata)
    return {
        "delta_chi2_data": data,
        "delta_chi2_prior": prior,
        "delta_objective": data + prior,
    }
