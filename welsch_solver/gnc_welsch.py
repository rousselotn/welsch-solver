"""
Full GNC-Welsch solver for CILWE (concealed integer learning-with-errors).

Model
-----
Given a public matrix ``C`` (m x n), a public vector ``z`` (m,) and a secret
``s`` in ``[-eta, eta]^n`` with ``z = C @ s + e``, where ``e`` is zero on the
informative rows and arbitrary on the concealed ones, recover ``s``.

Method
------
Graduated non-convexity on the Welsch loss

    sum_i sigma^2 (1 - exp(-r_i^2 / (2 sigma^2))),     r = z - C @ s_hat

minimized by half-quadratic alternation: for each scale, the inner IRLS loop is
run *to convergence* (box-constrained weighted least squares, then a weight
update ``w_i = exp(-r_i^2 / (2 sigma^2))``), and only then is the scale decayed.
This is the "full" variant; ``gnc_welsch_light.py`` decays the scale after every
single inner step instead.

Returns the rounded integer estimate and the iteration count.
"""

import time

import numpy as np

__all__ = ["solve"]

DEFAULT_MAX_ITER = 10000
DEFAULT_TIMEOUT = 60.0


def solve(
    C,
    z,
    eta,
    outer_max=30,
    inner_max=None,
    decay=0.75,
    min_sigma=0.01,
    inner_tol=1e-4,
    weight_floor=1e-6,
    max_iter=DEFAULT_MAX_ITER,
    timeout=DEFAULT_TIMEOUT,
):
    """Recover the CILWE secret by graduated non-convexity on the Welsch loss.

    Parameters
    ----------
    C : (m, n) array_like
        Public matrix.
    z : (m,) array_like
        Public vector, ``z = C @ s + e``.
    eta : int
        Coefficient bound of the secret; each iterate is projected onto
        ``[-eta, eta]^n``.
    outer_max : int
        Number of scales in the annealing schedule.
    inner_max : int, optional
        Cap on IRLS sweeps per scale.  Defaults to ``max_iter // outer_max``.
    decay : float
        Multiplicative scale decay applied once per outer iteration.
    min_sigma : float
        Floor on the scale; reaching it stops the anneal.
    inner_tol : float
        Sup-norm change below which the inner loop is considered converged.
    weight_floor : float
        Weights strictly below this are set to zero (outlier pruning).
    max_iter : int
        Budget used to derive ``inner_max`` when it is not given.
    timeout : float
        Wall-clock budget in seconds, checked once per outer iteration.

    Returns
    -------
    s_hat : (n,) ndarray of int64
    n_iterations : int
        Number of inner sweeps, not counting the sweep that meets
        ``inner_tol`` at each scale.
    """
    A = np.asarray(C, dtype=np.float64)
    b = np.asarray(z, dtype=np.float64)
    m, n = A.shape
    AT = A.T

    if inner_max is None:
        inner_max = max_iter // outer_max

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

    start_time = time.time()
    n_iterations = 0

    for _outer in range(outer_max):
        # --- inner loop: converge for a fixed sigma ---
        for _inner in range(inner_max):
            AT_W = AT * weights[np.newaxis, :]
            LHS = AT_W @ A + jitter
            RHS = AT_W @ b
            try:
                beta_est = np.linalg.solve(LHS, RHS)
            except np.linalg.LinAlgError:
                beta_est = np.linalg.lstsq(LHS, RHS, rcond=None)[0]

            beta_est = np.clip(beta_est, -eta, eta)
            residuals = np.abs(b - A @ beta_est)
            weights = np.exp(-(residuals ** 2) / (2 * current_sigma ** 2))
            # set the weights of gross outliers to exactly zero
            weights[weights < weight_floor] = 0.0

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