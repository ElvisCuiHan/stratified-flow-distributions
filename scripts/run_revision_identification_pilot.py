#!/usr/bin/env python3
"""T04 pilot: fixed-kernel targets, duplicates and prior sensitivity."""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm

from flowdistribution.identification import target_information
from flowdistribution.weight_newton import fit_kernel_weights_newton
from scripts.revision_pilot_common import append_checkpoint, execute, identification_seed

TRUE = np.array([.2, .3, .5])
STARTS = np.array([[.1, .4, .5], [.4, .1, .5], [.25, .25, .5], [.15, .15, .7]])
PRIORS = np.array([[.1, .4, .5], [.25, .25, .5], [.4, .1, .5]])
TARGETS = np.array([[1, 1, 0], [1, 0, 1], [1, 0, 0]])
NAMES = ("within_group", "cross_group", "first_weight")


def kernels(x, delta):
    return norm.logpdf(np.asarray(x)[:, None], [-delta / 2, delta / 2, 3.])


def fit_mle(logs, initial):
    offset = logs.max(axis=1)
    f = np.exp(logs - offset[:, None])
    trace = []
    def objective(w):
        p = f @ w
        return -np.mean(np.log(p) + offset), -np.mean(f / p[:, None], axis=0)
    def callback(w):
        trace.append(float(-objective(w)[0]))
    callback(initial)
    result = minimize(objective, initial, jac=True, method="SLSQP",
        bounds=[(1e-9, 1.)] * 3,
        constraints=[dict(type="eq", fun=lambda w: w.sum()-1,
                          jac=lambda w: np.ones(3))],
        callback=callback, options=dict(maxiter=500, ftol=1e-12))
    w = result.x
    gradient = -objective(w)[1]
    # The simplex directional optimality gap is zero at a concave optimum.
    kkt = float(gradient.max() - w @ gradient)
    return result, kkt, np.asarray(trace)


def target_intervals(logs, w, delta, stationary):
    info = target_information(logs, w, TARGETS, rank_rtol=1e-10)
    output = []
    for index, (name, a) in enumerate(zip(NAMES, TARGETS)):
        identified = delta > 0 or index == 0
        reason = ("population_unidentified" if not identified else
                  "nonstationary" if not stationary else
                  "boundary" if w.min() <= 1e-6 else
                  "numerical_null" if not info.in_numerical_row_space[index] else "available")
        se = (float(np.sqrt(info.conditional_variance_factor[index] / len(logs)))
              if reason == "available" else np.nan)
        estimate, truth = float(a @ w), float(a @ TRUE)
        lower, upper = estimate - 1.96 * se, estimate + 1.96 * se
        output.append(dict(target=name, truth=truth, estimate=estimate, error=estimate-truth,
            population_identified=identified, information_rank=info.rank,
            smallest_score_singular=float(info.singular_values[-1]),
            ci_status=reason, standard_error=se, lower=lower, upper=upper,
            covered=float(lower <= truth <= upper) if reason == "available" else np.nan))
    return output


def run(args):
    for scenario, delta in enumerate((0., .05, .2, 1.)):
        for rep in range(args.reps):
            fits, targets, traces = [], [], []
            seed = identification_seed(args.seed, args.n, scenario, rep,
                                       getattr(args, "stage", "pilot"))
            rng = np.random.default_rng(seed)
            z = rng.choice(3, args.n, p=TRUE)
            x = np.asarray([-delta/2, delta/2, 3.])[z] + rng.normal(size=args.n)
            np.savez_compressed(args.out / f"data_{scenario}_{rep}.npz", x=x, z=z)
            logs = kernels(x, delta)
            common = dict(delta=delta, rep=rep, seed=seed, n_train=args.n)
            results = []
            for start, initial in enumerate(STARTS):
                tic = time.perf_counter()
                result, kkt, trace = fit_mle(logs, initial)
                row = dict(**common, method="MLE", start=start, selected=False,
                    fit_seconds=time.perf_counter()-tic, log_likelihood=-result.fun,
                    optimizer_success=bool(result.success), message=str(result.message),
                    stationary=bool(result.success and kkt <= 1e-6), kkt=kkt,
                    boundary=bool(result.x.min() <= 1e-6), iterations=result.nit,
                    w1=result.x[0], w2=result.x[1], w3=result.x[2])
                fits.append(row)
                results.append((result, row))
                traces.extend(dict(**common, start=start, iteration=i, log_likelihood=v)
                              for i, v in enumerate(trace))
            best = max(range(len(results)), key=lambda j: -results[j][0].fun)
            result, row = results[best]
            row["selected"] = True
            near = [r.x for r, _ in results if -r.fun >= -result.fun - 1e-8]
            spread = np.ptp(np.asarray(near) @ TARGETS.T, axis=0)
            for i, item in enumerate(target_intervals(logs, result.x, delta, row["stationary"])):
                targets.append(dict(**common, **item, near_best_start_spread=spread[i],
                    near_best_starts=len(near)))
            for start, prior in enumerate(PRIORS):
                tic = time.perf_counter()
                fit = fit_kernel_weights_newton(logs, prior, pseudocount=5.,
                                               max_iter=100, kkt_tol=1e-8)
                fits.append(dict(**common, method="MAP_prior_sensitivity", start=start,
                    selected=False, fit_seconds=time.perf_counter()-tic,
                    log_likelihood=fit.trace[-1, 1], penalized_objective=fit.trace[-1, 0],
                    stationary=fit.converged, kkt=fit.kkt_residual,
                    boundary=bool(fit.weights.min() <= 1e-6), iterations=fit.iterations,
                    w1=fit.weights[0], w2=fit.weights[1], w3=fit.weights[2],
                    prior1=prior[0], prior2=prior[1], prior3=prior[2]))
            append_checkpoint(args.out, "fits", fits)
            append_checkpoint(args.out, "targets", targets)
            append_checkpoint(args.out, "traces", traces)
            print(f"delta={delta:g} rep={rep} completed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20261029)
    parser.add_argument("--max-seconds", type=float, default=300)
    parser.add_argument("--stage", choices=("pilot", "formal"), default="pilot")
    args = parser.parse_args()
    if args.reps < 1 or args.n < 20 or args.max_seconds <= 0:
        parser.error("Invalid pilot size or budget")
    execute(args, "scripts/run_revision_identification_pilot.py", run,
            deltas=[0, .05, .2, 1.], true_weights=TRUE, starts=STARTS, priors=PRIORS)
