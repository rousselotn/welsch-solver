"""
Full GNC-Welsch with hinge feasibility constraint, for CILWE.

Method
------
Same graduated non-convexity as ``gnc_welsch.py``, with an extra one-sided
quadratic penalty on residuals that the true secret cannot produce:

    sum_i sigma^2 (1 - exp(-r_i^2 / (2 sigma^2)))
        + mu * sum_i max(0, |r_i| - B)^2

The inner step is then the strictly convex box-constrained QP

    min_{s in [-eta, eta]^n}  ||z - C s||_W^2 + 2 mu sum_i max(0, |r_i| - B)^2

solved by warm-started projected FISTA at O(m n) per step on the cached weighted
Gram matrix.  The penalty is convex, so the surrogate stays strictly convex on
the box and the half-quadratic descent argument of the hinge-free solver still
applies (Proposition 1 of the paper).

Cost is roughly 10x the light variant per instance.

Choosing B
----------
The bound must be *valid*: the true secret has to satisfy ``|r_i| <= B``.  A B
that is too tight penalizes the true secret and degrades recovery.

* errors drawn independently of the equation, uniform on S consecutive integers
  centred at 0: ``B = (S - 1) / 2`` is exact (e.g. 8 for S = 17).  Pass it
  explicitly via ``hinge_B``.
* filter model of Damm et al. with threshold T (every ``|z_i| <= T``): concealed
  residuals satisfy ``|e_i| <= T + |<a_i, s>|``, so
  ``B = T + 3 sqrt(tau eta (eta + 1) / 3)`` covers three standard deviations of
  ``<a, s>``.  This is what ``default_hinge_B`` returns and what
  ``hinge_B=None`` falls back to.

Returns the rounded integer estimate and the iteration count.
"""

import time

import numpy as np

from ._hinge import _fista_hinge, _power_lam, default_hinge_B

__all__ = ["solve", "default_hinge_B"]

DEFAULT_MAX_ITER = 10000
DEFAULT_TIMEOUT = 60.0


def solve(
    C,
    z,
    eta,
    tau,
    hinge_B=None,
    filterthresh=17.0,
    mu=1.0,
    fista_iters=30,
    outer_max=30,
    inner_max=None,
    decay=0.75,
    min_sigma=0.01,
    inner_tol=1e-4,
    max_iter=DEFAULT_MAX_ITER,
    timeout=DEFAULT_TIMEOUT,
):
    """Recover the CILWE secret by GNC-Welsch under the feasibility constraint.

    Parameters
    ----------
    C : (m, n) array_like
        Public matrix.
    z : (m,) array_like
        Public vector, ``z = C @ s + e``.
    eta : int
        Coefficient bound of the secret; iterates are projected onto
        ``[-eta, eta]^n``.
    tau : int
        Number of nonzero entries per row of ``C``; only used to derive the
        default bound.
    hinge_B : float, optional
        Feasibility bound, see "Choosing B" above.  None falls back to
        ``default_hinge_B``.
    filterthresh : float
        Threshold T of the filter model, used only by the fallback bound.
    mu : float
        Weight of the hinge penalty.
    fista_iters : int
        Inner projected-FISTA sweeps per s-update.
    outer_max, inner_max, decay, min_sigma, inner_tol
        Annealing schedule, identical to the hinge-free full variant.
    max_iter : int
        Budget used to derive ``inner_max`` when it is not given.
    timeout : float
        Wall-clock budget in seconds, checked once per outer iteration.

    Returns
    -------
    s_hat : (n,) ndarray of int64
    n_iterations : int
    """
    A = np.asarray(C, dtype=np.float64)
    b = np.asarray(z, dtype=np.float64)
    m, n = A.shape
    AT = A.T

    if inner_max is None:
        inner_max = max_iter // outer_max
    if hinge_B is None:
        hinge_B = default_hinge_B(eta, tau, filterthresh=filterthresh)

    # Start from s = 0 rather than from the least-squares solution, which the
    # concealed samples corrupt; the initial residuals are then b itself.
    beta_est = np.zeros(n)
    residuals_init = np.abs(b)
    mad = np.median(residuals_init)

    sigma_in = max(mad * 2.0, 1.0)
    current_sigma = sigma_in

    last_estimate = np.zeros(n)
    last_rounded = np.zeros(n)
    beta_rounded = np.zeros(n)
    weights = np.exp(-(residuals_init ** 2) / (2 * sigma_in ** 2))

    rounded_stable = 0
    jitter = 1e-6 * np.eye(n)
    lmax = _power_lam(A, iters=10)

    start_time = time.time()
    n_iterations = 0

    for _outer in range(outer_max):
        # --- inner loop: alternate FISTA QP (s-update) and weights (w-update) ---
        for _inner in range(inner_max):
            AT_W = AT * weights[np.newaxis, :]
            G = AT_W @ A + jitter
            u = AT_W @ b
            L = lmax * (weights.max() + 2 * mu) + 1e-6
            beta_est = _fista_hinge(
                G, u, A, b, beta_est, mu, hinge_B, L, eta, iters=fista_iters
            )
            beta_est = np.clip(beta_est, -eta, eta)

            residuals = np.abs(b - A @ beta_est)
            weights = np.exp(-(residuals ** 2) / (2 * current_sigma ** 2))

            change = np.max(np.abs(beta_est - last_estimate))
            last_estimate = beta_est.copy()

            if change < inner_tol:
                break

            n_iterations += 1

        # --- local minimum reached for this sigma -> decay ---
        current_sigma = max(current_sigma * decay, min_sigma)

        beta_rounded = np.round(beta_est)
        if np.array_equal(beta_rounded, last_rounded):
            rounded_stable += 1
        else:
            rounded_stable = 0
        last_rounded = beta_rounded.copy()

        if rounded_stable > 3:
            break
        if current_sigma <= min_sigma:
            break
        if time.time() - start_time >= timeout:
            break

    return np.array(beta_rounded, dtype=np.int64), n_iterations