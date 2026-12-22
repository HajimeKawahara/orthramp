"""Check repeated applications, adjoints and fixed prediction distances."""

import jax
import numpy as np
import pytest
from numpy.testing import assert_allclose

from orthramp import factorize, fixed_distance, orthramp


def test_fixed_predictions():
    op = factorize([[1], [0], [0]], [1, 1, 1])
    m1, m2 = np.array([2, 9.6, 2.8]), np.array([-3, 10, 0])
    d2 = jax.jit(fixed_distance)(op, m1, m2)
    assert_allclose(d2, 8)
    v = op.apply(m1 - m2)
    assert_allclose(2 * v @ op.apply([10, -5, 1]) - d2, 1.6)
    op = factorize(np.empty((2, 0)), [1, 1])
    assert op.rank == 0
    assert_allclose(fixed_distance(op, [6, 0], [3, 0]), 9)


@pytest.mark.parametrize("dtype, tol", [(np.float32, 2e-5), (np.float64, 1e-12)])
def test_operator_matches_existing_outputs(dtype, tol):
    rng = np.random.default_rng(70)
    x, j, y = [rng.normal(size=s).astype(dtype) for s in [(9, 3), (9, 2), (9,)]]
    j[:, 1] = 2 * j[:, 0]
    std = np.linspace(0.5, 2, 9, dtype=dtype)
    out = orthramp(y, j, x, std)
    op = jax.jit(factorize)(j, std)
    assert op.rank == out["rank"] == 1
    assert_allclose(op.apply(y), out["normal_residual"], atol=tol)
    assert_allclose(op.apply(x), out["normal_responses"], atol=tol)
    assert_allclose(op.apply(y) @ x, y @ op.adjoint(x), atol=tol)
    assert_allclose(fixed_distance(op, x, x * 0), out["q"], rtol=tol)
    for i in range(3):
        assert_allclose(op.apply(x[:, i]), op.apply(x)[:, i], atol=tol)


@pytest.mark.parametrize("correlated", [False, True])
def test_masked_adjoint_and_direct_refits(correlated):
    rng = np.random.default_rng(325)
    mask = np.array([True, False, True, True, True, False, True])
    j, x, v = [rng.normal(size=s) for s in [(7, 2), (7, 3), (5, 3)]]
    if correlated:
        a = rng.normal(size=(7, 7))
        cov = a @ a.T + np.eye(7)
        chol = np.linalg.cholesky(cov[np.ix_(mask, mask)])
        op = factorize(j, mask=mask, cholesky=chol)
    else:
        std = np.arange(1, 8)
        chol = np.diag(std[mask])
        op = factorize(j, std, mask=mask)
    z = np.linalg.solve(chol, j[mask])
    w = np.linalg.solve(chol, x[mask])
    expected = w - z @ np.linalg.lstsq(z, w, rcond=None)[0]
    ax = jax.jit(op.apply)(x)
    atv = jax.jit(op.adjoint)(v)
    assert_allclose(ax, expected, atol=1e-12)
    assert_allclose(ax.T @ v, x.T @ atv, atol=1e-12)
    assert_allclose(atv[~mask], 0)
    grad = jax.grad(lambda m: fixed_distance(op, m, x[:, 1]) / 2)(x[:, 0])
    assert_allclose(grad, op.adjoint(ax[:, 0] - ax[:, 1]), atol=1e-12)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"noise_std": [1, 1], "cholesky": np.eye(2)},
        {"noise_std": [1, -1]},
        {"mask": [True, False], "cholesky": np.eye(2)},
        {"cholesky": [[1, 1], [0, 1]]},
        {"cholesky": [[0, 0], [1, 1]]},
        {"noise_std": [1, 1], "mask": [False, False]},
        {"noise_std": [1, 1], "mask": [0, 1]},
    ],
)
def test_invalid_inputs(options):
    with pytest.raises(ValueError):
        factorize([[1], [2]], **options)
