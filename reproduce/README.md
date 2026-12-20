# Reproducing the sample-complexity benchmark

This folder reproduces the dynamic benchmark of the paper (Section 4.2): for
each NIST level, error span and concealment rate `p`, the minimum number of
equations each solver needs for exact recovery, found by binary search. It
produces Figure 4 (level 2), its level 3 and level 5 counterparts in the full
version, and the running times of Table 2.

## Setup

```bash
pip install -e "..[reproduce]"      # the solvers, plus matplotlib
```

or `pip install -r requirements.txt`: the scripts use the `welsch_solver`
package of this checkout whether or not it is installed.

## A short run

```bash
python run_grid_A.py --workers 4 --levels 2 --spans tau --p 0.3 0.5 --trials 20 \
    --solvers Cauchy "GNC-Welsch Light" "GNC-Welsch Light+hinge" "Trimmed LS"
```

This takes about a minute on 4 cores and prints one line per cell:

```
[lvl 2 span  39] p=0.5   Cauchy                   -> m=1132 (2.211m*) t=0.109s  it=26.9  (6s)
[lvl 2 span  39] p=0.5   GNC-Welsch Light         -> m=852 (1.664m*)  t=0.14s  it=44.7  (8s)
[lvl 2 span  39] p=0.5   GNC-Welsch Light+hinge   -> m=772 (1.508m*)  t=0.252s  it=46.5  (15s)
[lvl 2 span  39] p=0.5   Trimmed LS               -> m=1312 (2.562m*) t=0.018s  it=12.8  (2s)
```

Instances are seeded, so `m` is the same on every machine; times are not.

## The full run

```bash
python run_grid_A.py --workers 24
```

runs the grid of the paper: levels 2, 3 and 5, the three spans, 19 concealment
rates, 100 instances per evaluation, all six solvers. It runs for a very long
time; the paper used 24 cores of an Intel Xeon Silver 4410Y, one instance per
core with single-threaded BLAS. Restrict it with `--levels`, `--spans`, `--p`
and `--solvers`.

Results go to `results_gridA/` (`--out` to change):

- `gridA_summary.csv`, one line per (level, span, p, solver): `m_min`,
  `m_min_over_m*`, mean and median time per instance at `m_min`, mean
  iterations. The run appends to this file and skips the cells already in it,
  so it can be interrupted and restarted.
- `gridA_lvl{level}_span{span}.pdf` and `.png`, written once the grid is done.
- `gridA_lvl{level}_span{span}.pkl`, the per-trial records.

## Solver labels

| Label | Solver | In the paper |
|---|---|---|
| `Cauchy` | `baselines.cauchy_irls` | the Cauchy solver of Damm et al., at scale 1 |
| `GNC-Welsch` | `welsch_solver.gnc_welsch` | Algorithm 4 without hinge (ablation) |
| `GNC-Welsch+Hinge` | `welsch_solver.gnc_welsch_hinge` | Algorithm 4; "GNC-Welsch" in Figure 4 and Table 2 |
| `GNC-Welsch Light` | `welsch_solver.gnc_welsch_light` | Algorithm 5 without hinge (ablation) |
| `GNC-Welsch Light+hinge` | `welsch_solver.gnc_welsch_light_hinge` | Algorithm 5; "GNC-Welsch Light" in Figure 4 and Table 2 |
| `Trimmed LS` | `welsch_solver.trimmed_ls` | Algorithm 6 |

## Protocol

- **Instances** come from the sampler of Damm et al. (`sampler.py`), with one
  line changed: the candidate error is drawn from `[-4T, 4T]` instead of
  `[-4 tau, 4 tau]`, which keeps the observation uniform on `[-T, T]` at spans
  above `tau`. At span `tau` the two samplers are identical.
- **Paired seeds.** Trial `t` of a cell (level, span, p) uses the same seed,
  hence the same instance, for every solver.
- **Success** is exact recovery of all 256 coefficients after rounding.
- **Pass rule.** An evaluation stops at its 5th failure, as in Damm et al., so
  a budget passes with at most 4 failures out of 100.
- **Binary search** on `m / m*` in `[1, 6]` with tolerance 0.05, where
  `m* = 256 / (1 - p)`. A cell that fails at `6 m*` is recorded as `>6m*`.
- **Timeout** of 60 seconds per instance, counted as a failure.
- **Oracle stop.** `Cauchy`, `GNC-Welsch Light` and `GNC-Welsch Light+hinge`
  stop as soon as their rounded iterate equals the secret, as the Cauchy
  solver of Damm et al. does. This shortens their running time. The other
  three solvers never see the secret. `--blind` runs all six without it.
- **Baseline.** `Cauchy` is a NumPy re-implementation of the solver of Damm et
  al.; `baselines.py` lists how it differs from the original.
- **Hinge bound.** The hinge solvers use
  `B = T + 3 sqrt(tau eta (eta + 1) / 3)`.
- **Trimmed LS** is given the true concealment rate and rounds its estimate
  without clipping it.

## Other experiments of the paper

The simulated attack of Section 4.4 and the attack on real traces of Section
4.5 were run with the code and data of Damm et al.
(<https://github.com/fgsect/concealed_ilwe>, folders `simulation_umts24/` and
`attack/`), with the solvers of this repository in place of theirs. Those
scripts and the ablation scripts of Section 4.3 are not part of this folder.

## Classifier search

`classifier_search/cilwe_sweep.db` is the Optuna database of the architecture
search behind the additional classifier of Section 4.5: one study,
`cilwe_l2_concealment`, with 200 trials (92 completed, 108 pruned), written by
Optuna 4.4.0.

```python
import optuna

study = optuna.load_study(
    study_name="cilwe_l2_concealment",
    storage="sqlite:///classifier_search/cilwe_sweep.db",
)
print(study.best_trial.params)
```

## Third-party code

`sampler.py` is from <https://github.com/fgsect/concealed_ilwe>, under the MIT
License reproduced in `LICENSE.concealed_ilwe`. `benchmark.py` follows the
protocol of the same repository.
