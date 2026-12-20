"""
GNC-Welsch Light with hinge feasibility constraint, for CILWE.

Method
------
The light (one sweep per scale) Welsch anneal, with an extra one-sided
quadratic penalty on residuals the true secret cannot produce:

    sum_i sigma^2 (1 - exp(-r_i^2 / (2 sigma^2)))
        + mu * sum_i max(0, |r_i| - B)^2

annealed with exactly the same schedule as the hinge-free light variant
(sigma_0 = 11.771, decay 0.9636, floor 0.1), so the pair is a clean ablation:
identical hyperparameters, only the inner solve changes.

That inner step is the strictly convex box-constrained QP

    min_{s in [-eta, eta]^n}  ||z - C s||_W^2 + 2 mu sum_i max(0, |r_i| - B)^2

solved by warm-started projected FISTA at O(m n) per step on the cached weighted
Gram matrix.  The penalty is convex, so the surrogate stays strictly convex on
the box.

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
    sigma_in=11.771,
    min_sigma=0.1,
    decay=0.9636,
    max_iter=DEFAULT_MAX_ITER,
    timeout=DEFAULT_TIMEOUT,
    s_true=None,
):
    """Recover the CILWE secret by light Welsch anneal under the feasibility constraint.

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
        Projected-FISTA sweeps per s-update.
    sigma_in, min_sigma, decay
        Annealing schedule, identical to the hinge-free light variant.
    max_iter : int
        Hard cap on outer sweeps.
    timeout : float
        Wall-clock budget in seconds, checked every 5 sweeps.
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

    if hinge_B is None:
        hinge_B = default_hinge_B(eta, tau, filterthresh=filterthresh)
    if s_true is not None:
        s_true = np.asarray(s_true)

    last_estimate = np.zeros(n)
    beta_est = np.zeros(n)
    beta_rounded = np.zeros(n)
    current_sigma = float(sigma_in)
    weights = np.ones(m)

    convergence_counter = 0
    jitter = 1e-10 * np.eye(n)
    lmax = _power_lam(A, iters=10)

    start_time = time.time()
    n_iterations = 0

    for t in range(max_iter):
        AT_W = AT * weights[np.newaxis, :]
        G = AT_W @ A + jitter
        u = AT_W @ b

        # inner step: projected FISTA on .5||r||_W^2 + mu * sum((|r| - B)_+^2)
        L = lmax * (weights.max() + 2 * mu) + 1e-10
        beta_est = _fista_hinge(
            G, u, A, b, last_estimate, mu, hinge_B, L, eta, iters=fista_iters
        )
        beta_rounded = np.round(beta_est)
        n_iterations += 1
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
        if (t % 5 == 0) and (time.time() - start_time >= timeout):
            break

    return np.array(beta_rounded, dtype=np.int64), n_iterations