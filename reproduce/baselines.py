"""
Baseline of the benchmark: the fixed-scale Cauchy IRLS of Damm et al.

This is a NumPy re-implementation of the ``cauchy`` method of
https://github.com/fgsect/concealed_ilwe (regression/regression.py): the same
loss and the same weights ``1 / (1 + r^2)`` at scale 1, solved through the
normal equations instead of scikit-learn.  It differs from the original in
these details: no intercept is fitted, the change between iterates is measured
in absolute value, the run stops after 6 consecutive sub-0.01 changes instead
of 10, and the timeout is 60 s instead of 120 s.
"""

import time

import numpy as np

__all__ = ["cauchy_irls"]


def cauchy_irls(C, z, s_true=None, max_iter=10000, timeout=60.0):
    """Recover the CILWE secret by Cauchy IRLS at fixed scale 1.

    ``s_true``, if given, stops the iteration as soon as the rounded iterate
    equals it, as the original implementation does.  See the README of this
    folder before using it.

    Returns the rounded integer estimate and the iteration count.
    """
    A = np.asarray(C, dtype=np.float64)
    b = np.asarray(z, dtype=np.float64)
    m, n = A.shape
    AT = A.T

    last_estimate = np.zeros(n)
    beta_rounded = np.zeros(n)
    weights = np.ones(m) / m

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

        beta_rounded = np.round(beta_est)
        if s_true is not None and np.all(beta_rounded == s_true):
            break

        residuals = np.abs(b - A @ beta_est)
        weights = 1 / (1 + residuals ** 2)
        weights /= np.sum(weights)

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
