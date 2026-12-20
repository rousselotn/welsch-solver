"""
GNC-Cauchy Light for CILWE (concealed integer learning-with-errors).

Returns the rounded integer estimate and the iteration count.
"""

import time

import numpy as np

__all__ = ["solve", "cauchy_weights"]

DEFAULT_MAX_ITER = 10000
DEFAULT_TIMEOUT = 60.0


def cauchy_weights(residuals, sigma, prune=0.0, normalise=True):
    """IRLS weights of the Cauchy loss at scale sigma.

    For ``rho_sigma(r) = (sigma^2 / 2) log(1 + (r/sigma)^2)`` the half-quadratic
    weight is ``rho'(r)/r = 1 / (1 + (r/sigma)^2)``.  At sigma = 1 this is
    exactly the ``1/(1+r^2)`` of the fixed-scale incumbent.

    ``normalise`` rescales so ``max(w) = 1``.  Weighted least squares is
    invariant to a global scaling of ``w``, so this never changes the s-step's
    minimiser; what it changes is the weight of everything that is NOT scaled by
    ``w`` -- here, the jitter.  It matters because Welsch and Cauchy weights
    decay at different rates: Welsch is pruned to exactly 0 with survivors near
    1, while Cauchy decays only polynomially, so at the bottom of the anneal a
    whole weight vector can sit orders of magnitude below Welsch's.  On a
    healthy residual mix this is a no-op (something is near zero, so max(w) is
    already ~1); it is insurance for the iterate where nothing is near zero and
    the loss block would otherwise be swamped by the fixed regulariser.  Keeping
    it on is also what makes the Welsch and Cauchy arms hand comparably scaled
    weight vectors to the same s-step.
    """
    s = max(float(sigma), 1e-12)
    w = 1.0 / (1.0 + (residuals / s) ** 2)
    if normalise and w.size:
        wmax = float(w.max())
        if wmax > 0.0:
            w = w / wmax
    if prune > 0.0:
        w = np.where(w < prune, 0.0, w)
    return w


def solve(
    C,
    z,
    eta,
    sigma_in=11.771,
    min_sigma=0.1,
    decay=0.9636,
    normalise=True,
    prune=0.0,
    strict_stop=False,
    max_iter=DEFAULT_MAX_ITER,
    timeout=DEFAULT_TIMEOUT,
    s_true=None,
):
    """Recover the CILWE secret by single-sweep annealed Cauchy IRLS.

    Parameters
    ----------
    C : (m, n) array_like
        Public matrix.
    z : (m,) array_like
        Public vector, ``z = C @ s + e``.
    eta : int
        Coefficient bound of the secret; each iterate is projected onto
        ``[-eta, eta]^n``.
    sigma_in : float
        Initial Cauchy scale.
    min_sigma : float
        Floor on the scale.
    decay : float
        Multiplicative decay, applied once per sweep.
    normalise, prune
        Passed to ``cauchy_weights``.  Defaults match the attack harness.
    strict_stop : bool
        False (default) is the ILWE-family rule and matches
        ``gnc_welsch_light.py``: exit on 6 consecutive sub-0.01 changes.  True
        blocks the exit until the scale has reached ``min_sigma`` and the
        rounded iterate has been stable for 5 sweeps.
    max_iter : int
        Hard cap on sweeps.
    timeout : float
        Wall-clock budget in seconds, measured from entry, checked every 10
        sweeps.
    s_true : (n,) array_like, optional
        Ground-truth secret.  If given, the loop exits as soon as the rounded
        iterate matches it.  This is an ORACLE and must be left at None for any
        honest benchmark: it does not merely save time, it also prevents the
        iteration from drifting away after passing through the solution.

    Returns
    -------
    s_hat : (n,) ndarray of int64
    n_iterations : int
    """
    A = np.asarray(C, dtype=np.float64)
    b = np.asarray(z, dtype=np.float64)
    m, n = A.shape
    AT = A.T

    if s_true is not None:
        s_true = np.asarray(s_true)

    last_estimate = np.zeros(n)
    last_rounded = np.full(n, np.inf)
    beta_est = np.zeros(n)
    beta_rounded = np.zeros(n)
    current_sigma = float(sigma_in)
    weights = np.ones(m)

    convergence_counter = 0
    rounded_stable = 0
    jitter = 1e-10 * np.eye(n)  # numerical stability of the normal equations

    start_time = time.time()
    n_iterations = 0

    for t in range(max_iter):
        AT_W = AT * weights[np.newaxis, :]
        LHS = AT_W @ A + jitter
        RHS = AT_W @ b
        try:
            beta_est = np.linalg.solve(LHS, RHS)
        except np.linalg.LinAlgError:
            beta_est = np.linalg.lstsq(LHS, RHS, rcond=None)[0]

        beta_est = np.clip(beta_est, -eta, eta)
        beta_rounded = np.round(beta_est)
        if s_true is not None and np.all(beta_rounded == s_true):
            break

        residuals = np.abs(b - A @ beta_est)
        weights = cauchy_weights(residuals, current_sigma,
                                 prune=prune, normalise=normalise)

        current_sigma = max(current_sigma * decay, min_sigma)

        change = np.max(np.abs(beta_est - last_estimate))
        if change < 0.01:
            convergence_counter += 1
        else:
            convergence_counter = 0
        if np.array_equal(beta_rounded, last_rounded):
            rounded_stable += 1
        else:
            rounded_stable = 0

        last_rounded = beta_rounded.copy()
        last_estimate = beta_est.copy()

        if strict_stop:
            if current_sigma <= min_sigma and rounded_stable >= 5:
                break
        elif convergence_counter > 5:
            break
        if (t % 10 == 0) and (time.time() - start_time >= timeout):
            break
        n_iterations += 1

    return np.array(beta_rounded, dtype=np.int64), n_iterations