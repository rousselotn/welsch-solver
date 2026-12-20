"""
Shared pieces of the hinge-constrained solvers: the feasibility bound and the
projected FISTA used for the inner step.
"""

import numpy as np

__all__ = ["default_hinge_B"]


def _power_lam(C, iters=10, rng=None):
    """Largest eigenvalue of C^T C by power iteration (for the FISTA step size)."""
    rng = rng or np.random.default_rng(0)
    v = rng.normal(size=C.shape[1])
    v /= np.linalg.norm(v)
    for _ in range(iters):
        v = C.T @ (C @ v)
        v /= np.linalg.norm(v)
    return float(v @ (C.T @ (C @ v)))


def default_hinge_B(eta, tau, filterthresh=17.0):
    """Feasibility bound B for the filter model of Damm et al. with threshold T.

    ``B = T + 3 sqrt(tau eta (eta + 1) / 3)``, covering three standard
    deviations of ``<a, s>``.  The bound that holds for every sample is
    ``T + eta * tau``.
    """
    return filterthresh + 3.0 * np.sqrt(tau * eta * (eta + 1) / 3.0)


def _fista_hinge(G, u, A, b, x0, mu, hinge_B, lmax, eta, iters=30):
    """Warm-started projected FISTA on

        min_{x in [-eta, eta]^n}  .5 x^T G x - u^T x
                                  + mu * sum_i max(0, |r_i| - hinge_B)^2,
        r = b - A x,

    i.e. the strictly convex inner step of the hinge-constrained solvers, with
    ``G`` the weighted Gram matrix and ``u = A^T W b``.  O(m n) per sweep.
    ``lmax`` is an upper bound on the Lipschitz constant of the gradient; it is
    estimated by power iteration when omitted.
    """
    if lmax is None:
        lmax = _power_lam(G) + 2.0 * mu * _power_lam(A)
    step = 1.0 / lmax
    y = x0.copy()
    x = x0.copy()
    tk = 1.0
    for _ in range(iters):
        r = b - A @ y
        g = 2 * mu * np.maximum(np.abs(r) - hinge_B, 0.0) * np.sign(r)
        xn = np.clip(y - step * (G @ y - u - A.T @ g), -eta, eta)
        tn = (1 + np.sqrt(1 + 4 * tk * tk)) / 2
        y = xn + ((tk - 1) / tn) * (xn - x)
        x, tk = xn, tn
    return x
