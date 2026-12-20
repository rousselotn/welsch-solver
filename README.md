<div align="center">

<h1>welsch-solver</h1>

<p>
  <b>Graduated non-convexity solvers for Concealed ILWE</b><br>
  Key recovery for ML-DSA from a side-channel leak on the signing nonce.
</p>

<p>
  <a href="#citation"><img alt="Paper: PKC 2027" src="https://img.shields.io/badge/paper-PKC%202027-b31b1b"></a>
  <img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img alt="Dependencies: NumPy only" src="https://img.shields.io/badge/dependencies-NumPy%20only-013243?logo=numpy&logoColor=white">
  <img alt="Target: ML-DSA (FIPS 204)" src="https://img.shields.io/badge/target-ML--DSA%20(FIPS%20204)-6a4ce2">
  <img alt="Field: side-channel analysis" src="https://img.shields.io/badge/field-side--channel%20analysis-00a888">
</p>

<p>
  <a href="#install">Install</a> |
  <a href="#quick-start">Quick start</a> |
  <a href="#solvers">Solvers</a> |
  <a href="#results">Results</a> |
  <a href="#reproducing-the-paper">Reproduce</a> |
  <a href="#citation">Cite</a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/gnc-dark.svg">
  <img src="docs/gnc-light.svg" width="100%" alt="On a toy problem, a solver run at a fixed small scale gets stuck in a local minimum, while a solver whose scale decreases reaches the global minimum.">
</picture>

<sub>A toy problem with 3 exact equations and 2 concealed ones. Drawn by <code>docs/make_figure.py</code>.</sub>

</div>

<br>

This is the code of the paper

> Paco Azevedo-Oliveira, Andersson Calle-Viera and Nathan Rousselot.
> **Solving Concealed ILWE by Graduated Non-Convexity.** PKC 2027.

## The problem

An ML-DSA signature is `z = y + c s₁`. A side channel that reveals when a
coefficient of the nonce `y` is zero turns signatures into linear equations on
the secret key. The side channel is sometimes wrong, and rejection sampling
then makes the equation worthless: it reveals nothing about the key. The
attacker is left with a *Concealed ILWE* instance (Damm et al.), a system
`z = C s + e` over the integers in which

- a fraction `1 - p` of the equations is exact (`e_i = 0`),
- a fraction `p` is concealed: the error is correlated with the equation
  itself, and the equation carries no information about `s`.

The secret is the vector that satisfies the most equations. Counting satisfied
equations is a discontinuous, non-convex objective.

## The idea

The solvers minimise the Welsch loss of the residuals `r = z - C s`,

$$\rho_\sigma(r) = \sigma^2 \left( 1 - e^{-r^2 / 2\sigma^2} \right).$$

For a large scale `σ` this is least squares, and as `σ` goes to 0 it counts the
violated equations, up to the factor `σ²`. A solver run at a small scale from
the start gets stuck in local minima. *Graduated non-convexity* starts at a large scale, where the
objective is easy to minimise, and lowers it step by step while following the
minimum, as in the figure above.

## Install

```bash
pip install git+https://github.com/rousselotn/welsch-solver
```

or, from a checkout, `pip install -e .`. The only dependency is NumPy.

## Quick start

```python
from welsch_solver import gnc_welsch_light, sample_cilwe

# ML-DSA-44 sizes: n = 256, secret in [-2, 2], 39 nonzero entries per row,
# and half of the equations concealed
C, z, s = sample_cilwe(m=1280, p=0.5, n=256, eta=2, tau=39, rng=0)

s_hat, n_iterations = gnc_welsch_light.solve(C, z, eta=2)
assert (s_hat == s).all()
```

`examples/quickstart.py` runs the four main solvers on one instance:

```text
1280 equations in 256 unknowns (2.5 m*), 52% concealed

trimmed least squares      recovered                  0.02 s    14 iterations
GNC-Welsch Light           recovered                  0.16 s    62 iterations
GNC-Welsch Light + hinge   recovered                  0.47 s    60 iterations
GNC-Welsch                 recovered                  0.44 s   141 iterations
```

## Solvers

Each solver is a module with a `solve(C, z, ...)` function. `C` is the `m × n`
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

### Which one?

Start with the cheapest solver and check each candidate key against the public
key before moving on to the next one:

```text
equations ---> p known? ---yes---> trimmed_ls
                  |                    |
                  no               wrong key
                  |                    v
                  +------------> gnc_welsch_light (+ hinge)
                                       |
                                   wrong key
                                       v
                                 gnc_welsch (+ hinge)
```

The full solvers cost roughly ten times more than the light ones. In our
benchmarks the hinge penalty helps for `p ≤ 0.9` and hurts at span `2ητ` with
`p ≥ 0.9`, so use it unless both the span and the concealment rate are extreme.

<details>
<summary><b>The feasibility bound of the hinge solvers</b></summary>
<br>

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

</details>

<details>
<summary><b>Stopping on the true secret</b></summary>
<br>

The light solvers accept `s_true`. When it is given, the iteration stops as soon
as the rounded iterate equals it. This is how the benchmark of Damm et al.
stops its solver, and `reproduce/` does the same. In an attack the secret is
unknown: leave `s_true` at `None`.

</details>

<details>
<summary><b>Default hyperparameters</b></summary>
<br>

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
optimisation on synthetic ML-DSA instances, and may need tuning again for other
parameters.

</details>

## Results

Equations needed for exact recovery, relative to the Cauchy solver of Damm et
al. (lower is better), on synthetic ML-DSA instances at the three NIST levels:

| Solver | Low span | Span `τ` | High span `2ητ` | Median time per instance |
|---|:---:|:---:|:---:|:---:|
| Cauchy (Damm et al.) | 1.00 | 1.00 | 1.00 | 0.08 to 0.24 s |
| Trimmed LS | 1.26 | 1.22 | 1.35 | 0.01 to 0.02 s |
| GNC-Welsch | **0.78** | **0.71** | **0.45** | 1.7 to 2.0 s |
| GNC-Welsch Light | 0.81 | 0.73 | 0.50 | 0.23 to 0.26 s |

<sub>Table 2 of the paper: geometric mean, over the cells that both solvers
solve, of the ratio of minimum budgets. Both GNC solvers run with the hinge
penalty.</sub>

On the power traces of a masked ML-DSA implementation published by Damm et al.,
annealing the scale of their Cauchy solver (`gnc_cauchy_light`) lowers the
number of signatures needed for full key recovery by 4% at level 2, 6% at level
3 and 13% at level 5 (Tables 4 and 5 of the paper, with their classifier).

## Reproducing the paper

The benchmark behind the sample-complexity figures of the paper is in
[`reproduce/`](reproduce/), with its own README. A short run takes about a
minute:

```bash
cd reproduce
python run_grid_A.py --workers 4 --levels 2 --spans tau --p 0.3 0.5 --trials 20 \
    --solvers Cauchy "GNC-Welsch Light" "GNC-Welsch Light+hinge" "Trimmed LS"
```

## Tests

```bash
pip install -e ".[test]"
pytest
```

## Citation

```bibtex
@inproceedings{welsch-cilwe,
  author    = {Paco Azevedo-Oliveira and Andersson Calle-Viera and Nathan Rousselot},
  title     = {Solving Concealed {ILWE} by Graduated Non-Convexity},
  booktitle = {Public-Key Cryptography -- {PKC} 2027},
  year      = {2027}
}
```

## Acknowledgements

The benchmark in `reproduce/` builds on the code of Damm et al.,
<https://github.com/fgsect/concealed_ilwe> (MIT License). The file
`reproduce/sampler.py` comes from that repository; its license is in
`reproduce/LICENSE.concealed_ilwe`.
