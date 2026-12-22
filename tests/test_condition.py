"""Check information and gains after profiling out competing responses."""

import jax
import numpy as np
import pytest
from numpy.testing import assert_allclose

from orthramp import condition, orthramp


def test_two_lines():
    out = orthramp([7, 5, 1], [[1], [0], [0]], [[2, -3], [9.6, 10], [2.8, 0]], [1] * 3)
    g = out["normal_responses"]
    c = condition(g[:, :1], g[:, 1:], residual=out["normal_residual"])
    assert c["rank"] == 1
    assert_allclose(c["rho"], [0.96])
    assert_allclose(c["retained"], [0.0784])
    assert_allclose(c["normal_residual"], [0, 0, 1])
    assert_allclose(c["q"], [7.84])
    assert_allclose(c["score"], [2.8])
    assert_allclose(c["score"] ** 2 / c["q"], [1])
    assert_allclose(2 * c["score"] - c["q"], [-2.24])


def test_degenerate_and_nearly_parallel():
    x = np.array([[1, -2, 0, 1], [0, 0, 0, 1e-9]])
    b = x[:, :1]
    out = condition(x, b)
    assert "score" not in out
    assert_allclose(out["rho"], [1, -1, np.nan, 1])
    assert_allclose(out["q"], [0, 0, 0, 1e-18], atol=0, rtol=1e-12)
    assert_allclose(out["retained"], [0, 0, np.nan, 1e-18], atol=0, rtol=1e-12)
    assert_allclose(out["resolved"], [False, False, False, True])
    for cols in (b * 0, b[:, :0]):
        c = condition(x, cols, residual=[1, 2])
        assert c["rank"] == 0
        assert_allclose(c["normal_responses"], x)
        assert_allclose(c["score"], x.T @ [1, 2])
        if cols.size:
            assert np.isnan(c["rho"]).all()


@pytest.mark.parametrize("dtype, tol", [(np.float32, 3e-5), (np.float64, 1e-10)])
def test_competitors_match_joint_refits(dtype, tol):
    rng = np.random.default_rng(725)
    y, j, b, x = [
        rng.normal(size=shape).astype(dtype)
        for shape in [(13,), (13, 2), (13, 2), (13, 3)]
    ]
    out = orthramp(y, j, np.column_stack((b, x)), np.ones_like(y))
    g, r = out["normal_responses"], out["normal_residual"]
    c = jax.jit(condition)(g[:, 2:], g[:, [1, 0, 1]], residual=r)
    assert c["rank"] == 2
    assert "rho" not in c
    z = np.column_stack((j, b))

    def refit(design, data):
        return data - design @ np.linalg.lstsq(design, data, rcond=None)[0]

    before = refit(z, y)
    assert_allclose(c["normal_residual"], before, atol=tol)
    for i, col in enumerate(x.T):
        single = condition(g[:, i + 2 : i + 3], g[:, :2], residual=r)
        h, q = c["score"][i], c["q"][i]
        assert_allclose([h, q], [single["score"][0], single["q"][0]], atol=tol)
        fixed = refit(z, y - col)
        free = refit(np.column_stack((z, col)), y)
        assert_allclose(2 * h - q, before @ before - fixed @ fixed, atol=tol)
        assert_allclose(h * h / q, before @ before - free @ free, atol=tol)


@pytest.mark.parametrize(
    "x,b,r",
    [
        ([1], [[1]], None),
        ([[1]], [1], None),
        ([[1]], [[1], [2]], None),
        ([[1]], [[1]], [[1]]),
        ([[1]], [[np.nan]], None),
    ],
)
def test_invalid_inputs(x, b, r):
    with pytest.raises(ValueError):
        condition(x, b, residual=r)
