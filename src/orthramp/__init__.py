"""Orthogonal Residual Analysis for Model Proposals."""

from .amplitude import evaluate_amplitude
from .core import (
    condition,
    normal_space_diagnostics,
    orthramp,
    orthramp_compare,
    orthramp_gaussian,
)
from .windows import select_orthramp_windows

__all__ = [
    "evaluate_amplitude",
    "orthramp",
    "condition",
    "orthramp_compare",
    "orthramp_gaussian",
    "select_orthramp_windows",
    "normal_space_diagnostics",
]
