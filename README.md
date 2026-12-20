# welsch-solver

Solvers for the Concealed ILWE problem based on Graduated Non-Convexity (GNC),
from the paper

> Paco Azevedo-Oliveira, Andersson Calle-Viera and Nathan Rousselot.
> *Solving Concealed ILWE by Graduated Non-Convexity.* PKC 2027.

A Concealed ILWE instance is a system `z = C s + e` over the integers in which
a fraction `p` of the equations is *concealed*: their error is correlated with
the equation and they carry no information about the secret `s`. The other
equations are exact. Such systems arise in side-channel attacks on ML-DSA, where
a leak on the nonce `y` turns each signature `z = y + c s1` into equations on
the secret key.

The solvers minimise the Welsch loss, whose scale interpolates between least
squares (large scale) and the count of nonzero residuals (small scale), and
decrease that scale during the optimisation instead of fixing it.

## Install

```bash
pip install git+https://github.com/rousselotn/welsch-solver
```

or, from a checkout, `pip install -e .`. The only dependency is NumPy.

## Quick start

```python
from welsch_solver import gnc_welsch_light, sample_cilwe

# ML-DSA-44 sizes: n = 256, secret in [-2, 2], 39 nonzero entries per row
C, z, s = sample_cilwe(m=1280, p=0.5, n=256, eta=2, tau=39, rng=0)

s_hat, n_iterations = gnc_welsch_light.solve(C, z, eta=2)
assert (s_hat == s).all()
```

`examples/quickstart.py` runs the four main solvers on one instance.

## Solvers

Each solver is a module with a `solve(C, z, ...)` function. `C` is the `m x n`
public matrix, `z` the `m` observations, `eta` the bound on the coefficients of
the secret. Every `solve` returns the rounded integer estimate (`int64`, length
`n`) and an iteration count.

| Module | Algorithm | Needs |
|---|---|---|
| `trimmed_ls` | Trimmed least squares, the hard-threshold limit of the family (Algorithm 6) | the concealment rate `p` |
| `gnc_welsch_light` | GNC-Welsch with one reweighting per scale (Algorithm 5, without hinge) | `eta` |
| `gnc_welsch_light_hinge` | The same, with the feasibility penalty (Algorithm 5) | `eta`, `tau`, a bound `B` |
| `gnc_welsch` | GNC-Welsch with the inner loop run to convergence at each scale (Algorithm 4, without hinge) | `eta` |
| `gnc_welsch_hinge` | The same, with the feasibility penalty (Algorithm 4) | `eta`, `tau`, a bound `B` |
| `gnc_cauchy_light` | The light schedule applied to the Cauchy loss | `eta` |

A reasonable order to try them in:

1. `trimmed_ls`, which is by far the cheapest but needs `p`.
2. `gnc_welsch_light`, or `gnc_cauchy_light`. Add the hinge penalty unless both
   the span of the error and the concealment rate are extreme: in our
   benchmarks it helps for `p <= 0.9` and hurts at span `2 * eta * tau` with
   `p >= 0.9`.
3. `gnc_welsch` or `gnc_welsch_hinge` if the time budget allows. They cost
   roughly ten times more.

### The feasibility bound

The hinge variants penalise residuals that the true secret cannot produce,
`|z_i - <C_i, s>| > B`. The bound must be valid: a `B` that is too tight
penalises the true secret.

- If every observation satisfies `|z_i| <= T` (the filter model of Damm et al.),
  pass `filterthresh=T`. The bound then defaults to
  `default_hinge_B(eta, tau, T) = T + 3 sqrt(tau eta (eta + 1) / 3)`, which
  covers three standard deviations of `<C_i, s>`. The bound that holds for
  every sample is `T + eta * tau`; pass it as `hinge_B` if you want it.
- Otherwise pass your own bound as `hinge_B`.

`filterthresh` defaults to 17, the low span of the paper at level 2. Set it for
your data.

### Stopping on the true secret

The light solvers accept `s_true`. When it is given, the iteration stops as soon
as the rounded iterate equals it. This is an oracle, meant for benchmarks that
follow the protocol of Damm et al.; leave it at `None` in an attack.

### Defaults

| Solver | Initial scale | Decay | Minimum scale | Tikhonov weight | Stops when |
|---|---|---|---|---|---|
| `gnc_welsch_light`, `gnc_welsch_light_hinge`, `gnc_cauchy_light` | 11.771 | 0.9636 per sweep | 0.1 (floor) | 1e-10 | the estimate moves by less than 0.01 for 6 sweeps in a row |
| `gnc_welsch`, `gnc_welsch_hinge` | `max(2 median(abs(z)), 1)` | 0.75 per scale | 0.01 | 1e-6 | the rounded estimate is the same at 5 scales in a row, the minimum scale is reached, or 30 scales have been run |

All solvers also stop after 60 seconds (`timeout`) or 10,000 iterations
(`max_iter`). In the full solvers the inner loop stops when the estimate moves
by less than 1e-4, and `gnc_welsch` sets weights below 1e-6 to zero. The hinge
variants use a hinge weight `mu = 1` and solve each inner step with 30
iterations of projected FISTA, started from the previous estimate.

The initial scale and decay of the light solvers were found by Bayesian
optimisation on synthetic ML-DSA instances. They are a starting point, not a
universal setting.

## Reproducing the paper

`reproduce/` holds the benchmark behind the sample-complexity figures of the
paper, and its own README.

## Tests

```bash
pip install -e ".[test]"
pytest
```

## Acknowledgements

The benchmark in `reproduce/` builds on the code of Damm et al.,
<https://github.com/fgsect/concealed_ilwe> (MIT License). The file
`reproduce/sampler.py` comes from that repository; its license is in
`reproduce/LICENSE.concealed_ilwe`.

## Citation

```bibtex
@inproceedings{welsch-cilwe,
  author    = {Paco Azevedo-Oliveira and Andersson Calle-Viera and Nathan Rousselot},
  title     = {Solving Concealed {ILWE} by Graduated Non-Convexity},
  booktitle = {Public-Key Cryptography -- {PKC} 2027},
  year      = {2027}
}
```
