#!/usr/bin/env python3
"""
Dynamic benchmark, across NIST levels.

Runs, for each level in --levels, each span (low, tau, "high" = 2*eta*tau,
resolved per level) and each concealment rate p:
    bisection on f = m/m* in [1, 6] on exact recovery over --trials paired
    instances (early stop at 5 failures out of 100), for every solver
    (Cauchy, GNC-Welsch, GNC-Welsch+Hinge, GNC-Welsch Light,
    GNC-Welsch Light+hinge, Trimmed LS).

Level independence: m* = 256/(1-p) for every level (per-polynomial
decoupling), so only (eta, tau) change between levels.

Checkpointing: appends one line per (level, span, p, solver) to
    results_gridA/gridA_summary.csv
and re-skips completed cells on restart, so a crash costs nothing. Figures
are written per (level, span) once the grid is done.

Usage:
    python3 run_grid_A.py --workers n_cores

With the default parameters, which are the ones of the paper, this runs for a
very long time. See README.md for a short run.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import argparse
import multiprocessing as mp

import benchmark
from benchmark import run_grid, plot_grid, SOLVERS, HIGH_SPAN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=24,
                    help='parallel instances (one per core)')
    ap.add_argument('--levels', type=int, nargs='+', default=[2, 3, 5],
                    help='NIST levels to sweep')
    ap.add_argument('--spans', nargs='+', default=['low', 'tau', 'high'],
                    help="spans to sweep; 'low' resolves to 17 / 40 / 24 per level, "
                         "'tau' to the level's tau (comparability with Damm et al.), 'high' to "
                         "2*eta*tau per level; a number is used as is")
    ap.add_argument('--trials', type=int, default=100,
                    help='instances per evaluation')
    ap.add_argument('--p', type=float, nargs='+',
                    default=[0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
                    help='concealment rates')
    ap.add_argument('--solvers', nargs='+', default=list(SOLVERS), choices=list(SOLVERS),
                    metavar='SOLVER', help=f'solvers to run, among: {", ".join(map(repr, SOLVERS))}')
    ap.add_argument('--blind', action='store_true',
                    help='run every solver without access to the secret (no oracle stop)')
    ap.add_argument('--out', default='results_gridA')
    args = ap.parse_args()

    benchmark.N_TRIALS = args.trials
    benchmark.FAIL_EARLY_STOP = max(1, round(0.05 * args.trials))
    benchmark.ORACLE_STOP = not args.blind

    print(f"Grid A | levels={args.levels} | spans={args.spans} "
          f"(high={ {l: HIGH_SPAN(l) for l in args.levels} }) | p={args.p} "
          f"| trials={args.trials} | workers={args.workers} | solvers={args.solvers} "
          f"| oracle stop={benchmark.ORACLE_STOP}",
          flush=True)

    with mp.Pool(args.workers) as pool:
        run_grid(levels=args.levels, spans=args.spans, p_grid=args.p, solvers=args.solvers,
                 outdir=args.out, pool=pool, workers=args.workers)
        for level in args.levels:
            for span in benchmark.resolve_spans(args.spans, level):
                plot_grid(level, span, args.solvers, args.p, args.out)

    print(f"done. Summary: {args.out}/gridA_summary.csv", flush=True)


if __name__ == '__main__':
    main()
