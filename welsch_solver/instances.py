"""
Synthetic CILWE instances, for trying the solvers out.

Model
-----
``z = C @ s + e`` with

* ``s`` uniform in ``{-eta, ..., eta}^n``,
* each row of ``C`` holding exactly ``tau`` nonzero entries in ``{-1, 1}``,
* a fraction ``p`` of *concealed* rows, whose observation ``z_i`` is uniform on
  ``{-T, ..., T}`` and independent of ``<C_i, s>``,
* the remaining rows *informative* (``e_i = 0``) and filtered so that
  ``|z_i| <= T``.

This is the error model of the paper written down directly.  The paper's
benchmarks do not use this function: they use the rejection sampler of Damm et
al., shipped in ``reproduce/sampler.py``.
"""

import numpy as np

__all__ = ["sample_cilwe"]


def _rows(rng, count, n, tau):
    """``count`` rows with exactly ``tau`` nonzero entries in {-1, 1}."""
    rows = np.zeros((count, n))
    support = np.argsort(rng.random((count, n)), axis=1)[:, :tau]
    signs = rng.choice([-1.0, 1.0], size=(count, tau))
    np.put_along_axis(rows, support, signs, axis=1)
    return rows


def sample_cilwe(m, p, n=256, eta=2, tau=39, T=None, rng=None):
    """Draw a CILWE instance.

    Parameters
    ----------
    m : int
        Number of samples.
    p : float
        Concealment rate, in ``[0, 1)``.
    n : int
        Dimension of the secret.
    eta : int
        Coefficient bound of the secret.
    tau : int
        Number of nonzero entries per row of ``C``.
    T : int, optional
        Bound on the observations, ``|z_i| <= T`` (the *span* of the error).
        Defaults to ``tau``.
    rng : numpy.random.Generator or int, optional
        Random generator, or a seed for one.

    Returns
    -------
    C : (m, n) ndarray
    z : (m,) ndarray
    s : (n,) ndarray of int64
        The secret.
    """
    rng = np.random.default_rng(rng)
    T = tau if T is None else int(T)

    s = rng.integers(-eta, eta + 1, size=n)
    C = _rows(rng, m, n, tau)
    z = C @ s

    concealed = rng.random(m) < p
    z[concealed] = rng.integers(-T, T + 1, size=int(concealed.sum()))

    # informative rows are subject to the same filter |z_i| <= T
    while True:
        bad = np.where(~concealed & (np.abs(z) > T))[0]
        if len(bad) == 0:
            break
        C[bad] = _rows(rng, len(bad), n, tau)
        z[bad] = C[bad] @ s

    return C, z, s.astype(np.int64)
