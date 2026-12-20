"""
Dynamic benchmark (Grid A): minimum number of equations m for exact key
recovery over 100 instances, vs concealment rate p, across the three NIST
levels and spans.

Protocol:
  - cells are (level, span, p, solver); levels change (eta, tau) only:
    (2,39), (4,49), (2,60). The budget axis is level-independent:
    m* = 256/(1-p) per instance (per-polynomial decoupling, cf. paper Rem. 2)
  - spans: 'low' (17 / 40 / 24 per level), 'tau' (39 / 49 / 60, comparability
    with Damm et al.), 'high' = 2*eta*tau (156 / 392 / 240), resolved per
    level; a number is used as is
  - PAIRED SEEDS: trial t of cell (level, span, p) uses the same seed for
    every solver
  - success = exact recovery of ALL 256 coefficients after rounding
  - an evaluation runs up to N_TRIALS instances and EARLY-STOPS after
    FAIL_EARLY_STOP failures (Damm et al. protocol); an m passes iff it has
    fewer failures than that over all N_TRIALS instances, i.e. at most 4
    failures out of 100 at the default settings
  - bisection on the budget f = m/m* in [1, 6], tolerance 0.05; cells unsolved
    at f = 6 are recorded as ">6m*"
  - per trial we log: seed, wall time, exact recovery, #iterations, the number
    of exact-zero residuals at the returned estimate, a certificate (at least
    half of the expected (1-p)*m informative equations hold exactly) and a
    false-convergence flag (failure before the timeout, without certificate)
  - timeout: 60 s per instance (enforced inside the solvers), logged as failure
  - ORACLE_STOP: the single-loop solvers (Cauchy, GNC-Welsch Light, with or
    without hinge) stop as soon as their rounded iterate equals the secret, as
    the Cauchy solver of Damm et al. does. Set it to False to run them without
    access to the secret (see README)

BLAS config: one instance per core, OMP_NUM_THREADS=1 (set in run_grid_A.py).
"""
import os
import csv
import pickle
from time import time as now

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from instance import ILWE, NIST_PARAMS, SOLVERS

# ---------------- protocol constants ----------------
N_TRIALS = 100
FAIL_EARLY_STOP = 5                        # round((1 - 0.95) * N_TRIALS)
TIMEOUT_S = 60.0
F_CAP = 6.0                                # bisection cap: beyond, record ">6m*"
F_TOL = 0.05
ORACLE_STOP = True

SIGMA_C    = lambda l: np.sqrt(NIST_PARAMS[l][1] * NIST_PARAMS[l][0] * (NIST_PARAMS[l][0] + 1) / 3)
HIGH_SPAN = lambda level: 2 * NIST_PARAMS[level][0] * NIST_PARAMS[level][1]
SPAN_FLOOR = lambda l: NIST_PARAMS[l][0] * NIST_PARAMS[l][1] / 5.0   # the low span is at least tau*eta/5
LOW_SPAN   = lambda l: 17 if l == 2 else int(np.ceil(max(2.0 * SIGMA_C(l), SPAN_FLOOR(l))))
M_STAR = lambda p: 256.0 / (1.0 - p)       # level-independent (decoupling)


def resolve_spans(spans, level):
    """Resolve symbolic spans per level: 'low' -> 17 / 40 / 24, 'tau' -> the
    level's tau (comparability with Damm et al.), 'high' -> 2*eta*tau. Numeric values pass
    through as ints."""
    out = []
    for s in spans:
        if s == 'high':
            out.append(HIGH_SPAN(level))
        elif s == 'tau':
            out.append(NIST_PARAMS[level][1])
        elif s == 'low':
            out.append(LOW_SPAN(level))
        else:
            out.append(int(s))
    return out


def seed_of(level, p_idx, trial):
    """Paired seeds: trial `trial` of cell (level, p_idx) is identical across solvers."""
    return 7_000_000 + 100_000 * level + 10_000 * p_idx + trial


def trial_task(args):
    """One instance evaluation (top-level function: picklable for multiprocessing)."""
    solver, m, p, level, span, seed, oracle_stop = args
    eta, tau = NIST_PARAMS[level]
    inst = ILWE(m, p, 256, eta=eta, tau=tau, seed=seed, filterthresh=span)
    found_s, dt, solved, n_it = inst.run(solver, oracle_stop=oracle_stop)
    if found_s is None:
        zeros = 0
    else:
        zeros = int(np.sum(np.abs(inst.z - inst.C @ found_s) < 0.5))
    cert = zeros >= 0.5 * (1.0 - p) * m
    false_conv = (not solved) and (dt < TIMEOUT_S) and (zeros < 0.5 * (1.0 - p) * m)
    return dict(solver=solver, m=int(m), p=float(p), level=int(level), span=int(span),
                seed=int(seed), time=float(dt), solved=bool(solved), n_it=int(n_it),
                zeros=zeros, cert=bool(cert), false_conv=bool(false_conv))


def evaluate_m_cell(solver, m, p, level, p_idx, span, pool, workers, n_trials=None):
    """Success rate at (solver, m, p, level, span) over paired seeds,
    early-stopping after FAIL_EARLY_STOP failures (waves of `workers` trials)."""
    if n_trials is None:
        n_trials = N_TRIALS
    rows, fails = [], 0
    for start in range(0, n_trials, workers):
        wave = [(solver, m, p, level, span, seed_of(level, p_idx, t), ORACLE_STOP)
                for t in range(start, min(start + workers, n_trials))]
        rows.extend(pool.map(trial_task, wave))
        fails = sum(1 for r in rows if not r['solved'])
        if fails >= FAIL_EARLY_STOP:
            break
    n = len(rows)
    rate = sum(r['solved'] for r in rows) / n
    passed = (fails < FAIL_EARLY_STOP) and (rate >= 0.95) and (n == n_trials)
    return dict(rate=rate, passed=passed, n=n, fails=fails,
                t_mean=float(np.mean([r['time'] for r in rows])),
                t_med=float(np.median([r['time'] for r in rows])),
                it_mean=float(np.mean([r['n_it'] for r in rows])),
                false_conv=sum(1 for r in rows if r['false_conv']),
                rows=rows)


def find_optimal_m(solver, p, level, p_idx, span, pool, workers):
    """Bisection on the budget f = m/m* in [1, F_CAP], tolerance F_TOL."""
    m_star = M_STAR(p)
    M = lambda f: int(np.ceil(f * m_star))

    cap = evaluate_m_cell(solver, M(F_CAP), p, level, p_idx, span, pool, workers)
    if not cap['passed']:
        return dict(status='>6m*', m=np.nan, f=np.nan, time=np.nan, it=np.nan,
                    rate_at_cap=cap['rate'], rows=cap['rows'])
    best = dict(status='ok', m=M(F_CAP), f=F_CAP,
                time=cap['t_mean'], time_med=cap['t_med'], it=cap['it_mean'],
                rows=cap['rows'])
    lo, hi = 1.0, F_CAP
    while hi - lo > F_TOL:
        mid = 0.5 * (lo + hi)
        st = evaluate_m_cell(solver, M(mid), p, level, p_idx, span, pool, workers)
        if st['passed']:
            best = dict(status='ok', m=M(mid), f=mid,
                        time=st['t_mean'], time_med=st['t_med'], it=st['it_mean'],
                        rows=st['rows'])
            hi = mid
        else:
            lo = mid
    return best


def _read_done(csv_path):
    done = set()
    if os.path.isfile(csv_path):
        with open(csv_path, newline='') as f:
            for row in csv.DictReader(f):
                done.add((int(row['level']), int(row['span']), float(row['p']), row['solver']))
    return done


def run_grid(levels=(2, 3, 5), spans=None, p_grid=None, solvers=None,
             outdir='results_gridA', pool=None, workers=24):
    if spans is None:
        spans = ['low', 'tau', 'high']
    if p_grid is None:
        p_grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    if solvers is None:
        solvers = list(SOLVERS)
    os.makedirs(outdir, exist_ok=True)
    csv_path = os.path.join(outdir, 'gridA_summary.csv')
    done = _read_done(csv_path)
    write_header = not os.path.isfile(csv_path)

    with open(csv_path, 'a', newline='') as fcsv:
        writer = csv.writer(fcsv)
        if write_header:
            writer.writerow(['level', 'span', 'p', 'solver', 'status', 'm_min',
                             'm_min_over_m*', 'time_mean_s', 'time_median_s',
                             'it_mean', 'rate_at_cap', 'timestamp'])
        results = {name: {} for name in solvers}
        for level in levels:
            for span in resolve_spans(spans, level):
                for p_idx, p in enumerate(p_grid):
                    for name in solvers:
                        if (level, span, float(p), name) in done:
                            continue
                        t0 = now()
                        res = find_optimal_m(name, p, level, p_idx, span, pool, workers)
                        stamp = now() - t0
                        row = [level, span, p, name, res['status'],
                               '' if np.isnan(res['m']) else int(res['m']),
                               '' if np.isnan(res['f']) else round(res['f'], 3),
                               '' if np.isnan(res['time']) else round(res['time'], 3),
                               '' if np.isnan(res.get('time_med', np.nan)) else round(res['time_med'], 3),
                               '' if np.isnan(res['it']) else round(res['it'], 1),
                               round(res.get('rate_at_cap', np.nan), 3) if res['status'] != 'ok' else '',
                               int(now())]
                        writer.writerow(row)
                        fcsv.flush()
                        results[name][(level, span, p)] = res
                        tag = f"m={row[5]} ({row[6]}m*)" if res['status'] == 'ok' else res['status']
                        print(f"[lvl {level} span {span:>3}] p={p:<5} {name:<24} -> {tag:<16} "
                              f"t={row[7]}s  it={row[9]}  ({stamp:.0f}s)", flush=True)
                # checkpoint pickle after each (level, span)
                with open(os.path.join(outdir, f'gridA_lvl{level}_span{span}.pkl'), 'wb') as fp:
                    pickle.dump(results, fp)
    return results


def plot_grid(level, span, solvers, p_grid, outdir):
    """3 panels for one (level, span): m_min/m* vs p (with the m* line), time,
    iterations. Reads the summary CSV so the figure is complete even after a
    resumed run."""
    csv_path = os.path.join(outdir, 'gridA_summary.csv')
    table = {}
    if os.path.isfile(csv_path):
        with open(csv_path, newline='') as f:
            for row in csv.DictReader(f):
                if int(row['level']) == level and int(row['span']) == span \
                        and row['status'] == 'ok':
                    table.setdefault(row['solver'], {})[float(row['p'])] = row
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))
    ps = np.array(p_grid)
    for name in solvers:
        d = table.get(name, {})
        xs = [p for p in p_grid if p in d]
        if xs:
            ax1.plot(xs, [float(d[p]['m_min_over_m*']) for p in xs], marker='o', label=name)
            ax2.plot(xs, [float(d[p]['time_mean_s']) for p in xs], marker='o', label=name)
            ax3.plot(xs, [float(d[p]['it_mean']) for p in xs], marker='o', label=name)
    ax1.plot(ps, np.ones_like(ps), 'k:', alpha=0.5, label='m* (counting bound)')
    ax1.set(yscale='log', xlabel='concealment rate p', ylabel='m_min / m*',
            title=f'min budget for exact recovery (level {level}, span {span})')
    ax1.legend(); ax1.grid(alpha=0.3)
    ax2.set(yscale='log', xlabel='concealment rate p', ylabel='mean time (s)',
            title='time at m_min')
    ax2.grid(alpha=0.3)
    ax3.set(yscale='log', xlabel='concealment rate p', ylabel='mean iterations',
            title='solver iterations at m_min')
    ax3.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f'gridA_lvl{level}_span{span}.pdf'))
    fig.savefig(os.path.join(outdir, f'gridA_lvl{level}_span{span}.png'), dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    import multiprocessing as mp
    with mp.Pool(4) as pool:
        st = evaluate_m_cell('GNC-Welsch Light', int(2.0 * M_STAR(0.3)), 0.3, 2, 0, 39, pool, 4,
                             n_trials=8)
        print('smoke:', st['rate'], st['passed'], st['t_mean'])
