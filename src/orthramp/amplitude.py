"""Evaluate individual candidate amplitudes from projected scores."""

import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from .core import _check_inputs


def evaluate_amplitude(h, q, *, fixed=None, lower=None, upper=None):
    """Compare free, fixed and interval-constrained gains for each candidate.

    Pass the signed score h and information q with matching shapes. Fixed
    values and bounds broadcast to this shape. An omitted side is unbounded.
    Positive gain means a reduction relative to amplitude zero. The fixed
    loss is relative to the optimum over both signs, regardless of bounds.
    For q = 0, h must be zero and all gains and losses vanish. Estimated
    amplitudes are then undefined (NaN). Validate values before JAX tracing.
    """
    h, q = map(jnp.asarray, (h, q))
    if h.shape != q.shape:
        raise ValueError("h and q must have the same shape.")
    _check_inputs(h=h, q=q)
    if not isinstance(q, Tracer) and np.any(np.asarray(q) < 0):
        raise ValueError("q must be nonnegative.")
    invalid = (q == 0) & (h != 0)
    if not isinstance(invalid, Tracer) and np.any(invalid):
        raise ValueError("h must be zero where q is zero.")

    dtype = jnp.result_type(h, q, 1.0)
    h, q = h.astype(dtype), q.astype(dtype)

    def parameter(name, value):
        value = jnp.asarray(value)
        _check_inputs(**{name: value})
        return jnp.broadcast_to(value, h.shape)

    def gain(a):
        return a * (2.0 * h - a * q)

    resolved = q > 0
    best = h / jnp.where(resolved, q, 1)
    result = {
        "resolved": resolved,
        "a_free": jnp.where(resolved, best, jnp.nan),
        "gain_free": best * h,
    }
    if fixed is not None:
        a = parameter("fixed", fixed)
        result["gain_fixed"] = gain(a)
        offset = a - best
        result["loss_fixed"] = (q * offset) * offset
    if lower is not None or upper is not None:
        lo = -jnp.inf if lower is None else parameter("lower", lower)
        hi = jnp.inf if upper is None else parameter("upper", upper)
        invalid = lo > hi
        if not isinstance(invalid, Tracer) and np.any(invalid):
            raise ValueError("lower must not exceed upper.")
        a = jnp.clip(best, lo, hi)
        result["a_bounded"] = jnp.where(resolved, a, jnp.nan)
        result["gain_bounded"] = gain(a)
    return result
