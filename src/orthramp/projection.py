"""Reusable whitening and normal-space projection in detector coordinates."""

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jax.scipy.linalg import solve_triangular

from .core import _check_inputs, _decompose, _remove


def _whiten(x, std, chol, *, transpose=False):
    if chol is not None:
        return solve_triangular(chol, x, lower=True, trans="T" if transpose else "N")
    return x / (std if x.ndim == 1 else std[:, None])


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["basis", "rank", "indices", "std", "chol"],
    meta_fields=["nobs"],
)
@dataclass(frozen=True)
class _Projection:
    basis: jax.Array
    rank: jax.Array
    indices: jax.Array | None
    std: jax.Array | None
    chol: jax.Array | None
    nobs: int

    def apply(self, x):
        """Select, whiten and project a vector or matrix of columns."""
        x = jnp.asarray(x)
        if x.ndim not in (1, 2) or x.shape[0] != self.nobs:
            raise ValueError("x must have one row per original pixel.")
        if self.indices is not None:
            x = x[self.indices]
        _check_inputs(x=x)
        return _remove(self.basis, _whiten(x, self.std, self.chol))

    def adjoint(self, v):
        """Apply the transpose, filling excluded detector pixels with zeros."""
        v = jnp.asarray(v)
        if v.ndim not in (1, 2) or v.shape[0] != self.basis.shape[0]:
            raise ValueError("v must have one row per selected pixel.")
        _check_inputs(v=v)
        x = _whiten(_remove(self.basis, v), self.std, self.chol, transpose=True)
        if self.indices is None:
            return x
        out = jnp.zeros((self.nobs, *x.shape[1:]), dtype=x.dtype)
        return out.at[self.indices].set(x)


def factorize(jacobian, noise_std=None, *, mask=None, cholesky=None):
    """Factor a baseline once for repeated projections without a residual.

    Give the full (nobs, npar) Jacobian and either nobs independent standard
    deviations or a lower Cholesky factor of the *selected* covariance.
    A fixed Boolean mask selects True pixels in detector order. Construct it
    outside JIT. Rebuild the operator if the Jacobian, mask or noise changes.

    The returned operator exposes the numerical rank and the linear maps
    apply and adjoint. Unlike candidate scoring, these maps keep roundoff
    components so that they remain linear.
    """
    j = jnp.asarray(jacobian)
    if j.ndim != 2 or not j.shape[0]:
        raise ValueError("jacobian must have shape (nobs, npar) with nobs > 0.")
    nobs = j.shape[0]
    indices = None
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != (nobs,) or mask.dtype != bool or not mask.any():
            raise ValueError(
                "mask must be a Boolean vector selecting at least one pixel."
            )
        indices = jnp.asarray(np.flatnonzero(mask))
        j = j[indices]
    _check_inputs(jacobian=j)
    if (noise_std is None) == (cholesky is None):
        raise ValueError("Supply exactly one of noise_std and cholesky.")
    if noise_std is not None:
        noise_std = jnp.asarray(noise_std)
        if noise_std.shape != (nobs,):
            raise ValueError("noise_std must have shape (nobs,).")
        if indices is not None:
            noise_std = noise_std[indices]
        _check_inputs(noise_std=noise_std)
    else:
        cholesky = jnp.asarray(cholesky)
        if cholesky.shape != (j.shape[0], j.shape[0]):
            raise ValueError("cholesky must match the selected pixels.")
        _check_inputs(cholesky=cholesky)
        if not isinstance(cholesky, Tracer):
            factor = np.asarray(cholesky)
            if np.any(np.triu(factor, 1)) or np.any(np.diag(factor) <= 0):
                raise ValueError(
                    "cholesky must be lower triangular with positive diagonal."
                )
    basis, _, _, keep, _ = _decompose(_whiten(j, noise_std, cholesky))
    return _Projection(basis, keep.sum(), indices, noise_std, cholesky, nobs)


def fixed_distance(op, m1, m2):
    """Return squared separation for two fixed predictions, one value per column."""
    m1, m2 = jnp.asarray(m1), jnp.asarray(m2)
    if m1.shape != m2.shape:
        raise ValueError("Predictions must have the same shape.")
    return jnp.sum(op.apply(m1 - m2) ** 2, axis=0)
