"""
GNC-Welsch Light solver for CILWE (concealed integer learning-with-errors).

Method
------
Same Welsch loss and half-quadratic weights as the full variant

    w_i = exp(-r_i^2 / (2 sigma^2)),     r = z - C @ s_hat

but the scale is decayed after *every* weighted least-squares solve instead of
after an inner loop run to convergence.  One sweep per scale makes this roughly
an order of magnitude cheaper than ``gnc_welsch.py``, which is why it is recommended
to be used first.

The default schedule is the one of the paper, found by Bayesian optimisation:
``sigma_0 = 11.771``, geometric decay ``0.9636``, floor ``0.1``.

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
    sigma_in=11.771,
    min_sigma=0.1,
    decay=0.9636,
    max_iter=DEFAULT_MAX_ITER,
    timeout=DEFAULT_TIMEOUT,
    s_true=None,
):
    """Recover the CILWE secret by single-sweep annealed Welsch IRLS.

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
        Initial Welsch scale.
    min_sigma : float
        Floor on the scale.
    decay : float
        Multiplicative scale decay, applied once per sweep.
    max_iter : int
        Hard cap on sweeps.
    timeout : float
        Wall-clock budget in seconds, checked every 10 sweeps.
    s_true : (n,) array_like, optional
        Ground-truth secret, for benchmarks only.  If given, the loop exits as
        soon as the rounded iterate matches it.  This is an oracle: besides
        saving time, it can turn a failure into a success when the iteration
        passes through the secret and then leaves it.  Leave it at None in an
        attack.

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
    beta_est = np.zeros(n)
    beta_rounded = np.zeros(n)
    current_sigma = float(sigma_in)
    weights = np.ones(m)

    convergence_counter = 0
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
        weights = np.exp(-(residuals ** 2) / (2 * current_sigma ** 2))

        current_sigma = max(current_sigma * decay, min_sigma)

        change = np.max(np.abs(beta_est - last_estimate))
        if change < 0.01:
            convergence_counter += 1
        else:
            convergence_counter = 0
        last_estimate = beta_est.copy()

        if convergence_counter > 5:
            break
        if (t % 10 == 0) and (time.time() - start_time >= timeout):
            break
        n_iterations += 1

    return np.array(beta_rounded, dtype=np.int64), n_iterations