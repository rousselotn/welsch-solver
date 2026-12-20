"""
CILWE instances of the benchmark, and the solvers run on them.

``ILWE`` draws an instance with the sampler of Damm et al. (``sampler.py``) and
``SOLVERS`` maps the labels used in the paper's figures to the solvers of the
``welsch_solver`` package.
"""

import sys
import time
from pathlib import Path

import numpy as np

# use the package of this checkout, whether or not it is installed
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from welsch_solver import (  # noqa: E402
    gnc_welsch,
    gnc_welsch_hinge,
    gnc_welsch_light,
    gnc_welsch_light_hinge,
    trimmed_ls,
)

from baselines import cauchy_irls  # noqa: E402
from sampler import generate_sample  # noqa: E402

NIST_PARAMS = {2: (2, 39), 3: (4, 49), 5: (2, 60)}   # level -> (eta, tau)
DIMENSION = 256


class ILWE:
    """Instance of Concealed ILWE, ``z = C @ s + e``.

    m: number of equations
    p: concealment rate
    n: dimension
    seed: seed of the instance (NumPy's global generator)
    filterthresh: bound T on |z| in the filter model of Damm et al. (the span)
    """

    def __init__(self, m, p, n=DIMENSION, eta=2, tau=39, seed=None, filterthresh=17):
        self.m = m
        self.n = n
        self.p = p
        self.eta = eta
        self.tau = tau
        self.filterthresh = filterthresh
        if seed is not None:
            np.random.seed(seed)
        self.C, self.z, self.e, self.s = generate_sample(
            m, tau, p, dim=n, eta=eta, filterthresh=filterthresh)

    def run(self, solver, oracle_stop=True):
        """Run the solver labelled ``solver`` (a key of ``SOLVERS``).

        Returns (estimate or None, seconds, exact recovery, iterations).  A
        solver that raises counts as a failure.
        """
        s_true = self.s if oracle_stop else None
        t0 = time.time()
        try:
            s_hat, n_iterations = SOLVERS[solver](self, s_true)
        except Exception:
            s_hat, n_iterations = None, 0
        seconds = time.time() - t0
        solved = s_hat is not None and bool((s_hat == self.s).all())
        return s_hat, seconds, solved, n_iterations


# Each entry takes (instance, s_true) and returns (estimate, iterations).
# s_true is the stopping oracle of the benchmark protocol (see README); only
# the single-loop solvers take it.

def _cauchy(inst, s_true):
    return cauchy_irls(inst.C, inst.z, s_true=s_true)


def _gnc_welsch(inst, s_true):
    return gnc_welsch.solve(inst.C, inst.z, inst.eta)


def _gnc_welsch_hinge(inst, s_true):
    return gnc_welsch_hinge.solve(inst.C, inst.z, inst.eta, inst.tau,
                                  filterthresh=inst.filterthresh)


def _gnc_welsch_light(inst, s_true):
    return gnc_welsch_light.solve(inst.C, inst.z, inst.eta, s_true=s_true)


def _gnc_welsch_light_hinge(inst, s_true):
    return gnc_welsch_light_hinge.solve(inst.C, inst.z, inst.eta, inst.tau,
                                        filterthresh=inst.filterthresh, s_true=s_true)


def _trimmed_ls(inst, s_true):
    return trimmed_ls.solve(inst.C, inst.z, inst.p)


SOLVERS = {
    'Cauchy':                 _cauchy,
    'GNC-Welsch':             _gnc_welsch,
    'GNC-Welsch+Hinge':       _gnc_welsch_hinge,
    'GNC-Welsch Light':       _gnc_welsch_light,
    'GNC-Welsch Light+hinge': _gnc_welsch_light_hinge,
    'Trimmed LS':             _trimmed_ls,
}
