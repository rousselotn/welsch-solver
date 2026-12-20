"""
Recover an ML-DSA-sized secret (n = 256, level 2) from a Concealed ILWE
instance in which half of the equations are concealed.

    python examples/quickstart.py
"""

import time

import numpy as np

from welsch_solver import (
    gnc_welsch,
    gnc_welsch_light,
    gnc_welsch_light_hinge,
    sample_cilwe,
    trimmed_ls,
)

n, eta, tau = 256, 2, 39          # ML-DSA-44
p = 0.5                           # concealment rate
m_star = n / (1 - p)              # fewer equations than this cannot work
m = int(2.5 * m_star)

C, z, s = sample_cilwe(m, p, n=n, eta=eta, tau=tau, rng=0)
print(f"{m} equations in {n} unknowns ({m / m_star:.1f} m*), {np.mean(z != C @ s):.0%} concealed\n")

solvers = {
    # cheapest; needs the concealment rate
    "trimmed least squares": lambda: trimmed_ls.solve(C, z, p, eta=eta),
    # the recommended default
    "GNC-Welsch Light": lambda: gnc_welsch_light.solve(C, z, eta),
    # adds the bound |residual| <= B, derived from the bound on |z| (filterthresh)
    "GNC-Welsch Light + hinge": lambda: gnc_welsch_light_hinge.solve(C, z, eta, tau, filterthresh=tau),
    # most thorough, slowest
    "GNC-Welsch": lambda: gnc_welsch.solve(C, z, eta),
}

for name, solve in solvers.items():
    t0 = time.time()
    s_hat, n_iterations = solve()
    wrong = int(np.count_nonzero(s_hat != s))
    status = "recovered" if wrong == 0 else f"{wrong} wrong coefficients"
    print(f"{name:<26} {status:<24} {time.time() - t0:6.2f} s  {n_iterations:>4} iterations")
