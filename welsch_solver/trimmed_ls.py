"""
Trimmed least squares for CILWE (concealed integer learning-with-errors).

Method
------
The hard-threshold limit of the GNC-Welsch solvers: an IRLS iteration with
{0, 1}-valued weights, where a sample is kept if its residual is among the
``k = ceil((1 - trim_fraction) * m)`` smallest.  Each step refits ordinary
least squares on the kept set, then re-selects the kept set from the new
residuals (the concentration steps of FAST-LTS).  The trimmed objective never
increases and the kept set stabilises after finitely many steps.

The Gram matrix is maintained incrementally: only the rows that enter or leave
the kept set are added or subtracted, so a step costs O(m n + s n^2 + n^3) with
s the number of swapped rows.

This is the cheapest solver of the family and the one to try first, but unlike
the GNC solvers it needs the concealment rate as an input.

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
    trim_fraction,
    eta=None,
    ridge=1e-8,
    max_iter=DEFAULT_MAX_ITER,
    timeout=DEFAULT_TIMEOUT,
):
    """Recover the CILWE secret by trimmed least squares.

    Parameters
    ----------
    C : (m, n) array_like
        Public matrix.
    z : (m,) array_like
        Public vector, ``z = C @ s + e``.
    trim_fraction : float
        Fraction of samples to discard, in ``[0, 1)``.  Set it to the
        concealment rate ``p``.
    eta : int, optional
        Coefficient bound of the secret.  If given, the final estimate is
        clipped to ``[-eta, eta]^n`` before rounding.  None (default) rounds
        the unclipped estimate.
    ridge : float
        Tikhonov weight added to the Gram matrix for numerical stability.
    max_iter : int
        Hard cap on concentration steps.
    timeout : float
        Wall-clock budget in seconds, checked every 5 steps.

    Returns
    -------
    s_hat : (n,) ndarray of int64
    n_iterations : int
    """
    A = np.asarray(C, dtype=np.float64)
    b = np.asarray(z, dtype=np.float64)
    m, n = A.shape

    keep = int(np.ceil((1.0 - trim_fraction) * m))
    mask = np.ones(m, dtype=bool)
    G = A.T @ A + ridge * np.eye(n)
    u = A.T @ b

    start_time = time.time()
    n_iterations = 0

    for _ in range(max_iter):
        x = np.linalg.solve(G, u)
        n_iterations += 1

        residuals = np.abs(b - A @ x)
        new_mask = np.zeros(m, dtype=bool)
        new_mask[np.argpartition(residuals, keep - 1)[:keep]] = True
        if np.array_equal(new_mask, mask):
            break

        # update the Gram matrix with the rows that left / entered the kept set
        removed = np.where(mask & ~new_mask)[0]
        added = np.where(~mask & new_mask)[0]
        if len(removed):
            G -= A[removed].T @ A[removed]
            u -= A[removed].T @ b[removed]
        if len(added):
            G += A[added].T @ A[added]
            u += A[added].T @ b[added]
        mask = new_mask

        if (n_iterations % 5 == 0) and (time.time() - start_time >= timeout):
            break

    x = np.linalg.solve(G, u)
    if eta is not None:
        x = np.clip(x, -eta, eta)
    return np.array(np.round(x), dtype=np.int64), n_iterations
