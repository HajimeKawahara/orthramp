"""Orthogonal Residual Analysis for Model Proposals."""

from .core import (
    normal_space_diagnostics,
    orthramp,
    orthramp_compare,
    orthramp_gaussian,
    gaussian_gain,
)
from .windows import select_orthramp_windows

__all__ = [
    "orthramp",
    "orthramp_compare",
    "orthramp_gaussian",
    "gaussian_gain",
    "select_orthramp_windows",
    "normal_space_diagnostics",
]
