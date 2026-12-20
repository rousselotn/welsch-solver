"""
Graduated non-convexity solvers for Concealed ILWE.

Every solver is a module exposing ``solve(C, z, ...)``, which returns the
rounded integer estimate of the secret and an iteration count:

    gnc_welsch_light        one reweighting per scale (start here)
    gnc_welsch_light_hinge  ... with the feasibility (hinge) penalty
    gnc_welsch              inner IRLS loop run to convergence at each scale
    gnc_welsch_hinge        ... with the feasibility (hinge) penalty
    gnc_cauchy_light        the light schedule on the Cauchy loss
    trimmed_ls              trimmed least squares, the hard-threshold limit

``sample_cilwe`` draws a synthetic instance to try them on.
"""

from . import (
    gnc_cauchy_light,
    gnc_welsch,
    gnc_welsch_hinge,
    gnc_welsch_light,
    gnc_welsch_light_hinge,
    trimmed_ls,
)
from ._hinge import default_hinge_B
from .instances import sample_cilwe

__version__ = "0.1.0"

__all__ = [
    "gnc_welsch",
    "gnc_welsch_light",
    "gnc_welsch_hinge",
    "gnc_welsch_light_hinge",
    "gnc_cauchy_light",
    "trimmed_ls",
    "default_hinge_B",
    "sample_cilwe",
]
