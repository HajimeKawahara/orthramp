"""Orthogonal Residual Analysis for Model Proposals."""

from .amplitude import evaluate_amplitude
from .core import (
    condition,
    normal_space_diagnostics,
    orthramp,
    orthramp_compare,
    orthramp_gaussian,
    gaussian_gain,
)
from .projection import factorize, fixed_distance
from .windows import select_orthramp_windows

__all__ = [
    "evaluate_amplitude",
    "orthramp",
    "condition",
    "orthramp_compare",
    "orthramp_gaussian",
    "gaussian_gain",
    "select_orthramp_windows",
    "normal_space_diagnostics",
    "factorize",
    "fixed_distance",
]
