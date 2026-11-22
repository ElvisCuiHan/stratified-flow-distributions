#!/usr/bin/env python3
"""T05 pilot: joint noisy curved-branch fitting and quadrature checks."""
import argparse
import sys
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp
from scipy.stats import multivariate_normal
from scripts.revision_pilot_common import checkpoint, execute, projected_gradient

BOUNDS = [(-4., 4.), (-4., 4.), (-4., 4.), (np.log(.03), np.log(.5))]
STARTS = np.array([[logit(.7), 0, 0, np.log(.12)],
                   [logit(.9), 1, -1, np.log(.25)],
                   [logit(.5), -1, 1, np.log(.06)]])


def basis(s):
    u = 2 * np.asarray(s) - 1
    return np.stack((u, u*u - 1/3), axis=-1)


def curve(s):
    return np.stack((2 * np.asarray(s) - 1, .7 * np.sin(2*np.pi*np.asarray(s))), axis=-1)


@lru_cache(maxsize=20)
def rule(m):
    s, w = np.polynomial.legendre.leggauss(m)
    s, w = (s+1)/2, w/2
    return s, w, basis(s), curve(s)


class GridLikelihood:
    def __init__(self, x, m):
        self.x = np.asarray(x)
        _, weights, self.b, centers = rule(m)
        self.logw = np.log(weights)
        self.dist2 = np.sum((self.x[:, None, :] - centers[None, :, :])**2, axis=2)
        self.residual = multivariate_normal.logpdf(self.x, mean=np.zeros(2), cov=2.25*np.eye(2))

    def evaluate(self, theta):
        mass, sigma = expit(theta[0]), np.exp(theta[3])
        node_logits = self.logw + self.b @ theta[1:3]
        kappa = np.exp(node_logits - logsumexp(node_logits))
        center = kappa @ self.b
        terms = (np.log(mass) + np.log(kappa)[None, :] - np.log(2*np.pi)
                 - 2*theta[3] - self.dist2/(2*sigma*sigma))
        logs = logsumexp(np.c_[terms, np.log1p(-mass)+self.residual], axis=1)
        resp = np.exp(terms - logs[:, None])
        scores = np.column_stack((resp.sum(axis=1)-mass,
            resp @ (self.b-center),
            np.sum(resp*(-2+self.dist2/(sigma*sigma)), axis=1)))
        return logs, scores

    def objective(self, theta):
        logs, scores = self.evaluate(theta)
        return -float(logs.mean()), -scores.mean(axis=0)


def sample(n, sigma, seed):
    rng = np.random.default_rng(seed)
    z = rng.uniform(size=n) < .85
    eta = np.array([1., -.6])
    accepted = []
    remaining = int(z.sum())
    envelope = abs(eta[0]) + 2/3*abs(eta[1])
    while remaining:
        proposal = rng.uniform(size=max(64, 4*remaining))
        keep = proposal[np.log(rng.uniform(size=len(proposal))) <= basis(proposal)@eta-envelope]
        keep = keep[:remaining]
        accepted.extend(keep)
        remaining -= len(keep)
    s = np.asarray(accepted)
    x = 1.5*rng.normal(size=(n, 2))
    x[z] = curve(s) + sigma*rng.normal(size=(len(s), 2))
    return x, z, s


def hessian(model, theta, step=1e-4):
    columns = []
    for j in range(4):
        shift = np.eye(4)[j]*step
        columns.append((model.objective(theta+shift)[1]-model.objective(theta-shift)[1])/(2*step))
    h = np.column_stack(columns)
    return (h+h.T)/2


def adaptive(x, theta, quadrature="gk21", tolerance=1e-10):
    """Independent continuous numerator/normalizer integrals and their scores."""
    x = np.asarray(x)
    sigma, mass = np.exp(theta[3]), expit(theta[0])
    def integrand(s):
        b = basis(s)
        weight = np.exp(b @ theta[1:3])
        d2 = np.sum((x-curve(s))**2, axis=1)
        density = weight*np.exp(-d2/(2*sigma*sigma))/(2*np.pi*sigma*sigma)
        return np.r_[weight, weight*b, density, density*b[0], density*b[1],
                     density*(-2+d2/(sigma*sigma))]
    integral, error, info = quad_vec(integrand, 0, 1, epsabs=tolerance/100,
        epsrel=tolerance, quadrature=quadrature, points=np.linspace(0,1,11)[1:-1],
        full_output=True)
    n = len(x)
    z, mean_b = integral[0], integral[1:3]/integral[0]
    tube = integral[3:3+n]/z
    q = multivariate_normal.pdf(x, mean=np.zeros(2), cov=2.25*np.eye(2))
    density = mass*tube+(1-mass)*q
    tube_resp = mass*tube/density
    derivatives = np.column_stack((integral[3+n:3+2*n], integral[3+2*n:3+3*n]))/z
    eta_score = mass*(derivatives-tube[:, None]*mean_b)/density[:, None]
    sigma_score = mass*integral[3+3*n:3+4*n]/z/density
    scores = np.column_stack((tube_resp-mass, eta_score, sigma_score))
    return np.log(density), scores, dict(success=bool(info.success),
        estimated_absolute_error=float(error), evaluations=int(info.neval))


def fit_grid(x, m, initial):
    model = GridLikelihood(x, m)
    trace = []
    def callback(theta):
        value, gradient = model.objective(theta)
        trace.append([value, projected_gradient(theta, -gradient, BOUNDS)])
    callback(initial)
    fit = minimize(model.objective, initial, method="L-BFGS-B", jac=True,
        bounds=BOUNDS, callback=callback,
        options=dict(maxiter=300, ftol=1e-12, gtol=1e-7, maxls=40))
    callback(fit.x)
    return fit, np.asarray(trace)


def run(args):
    fits, selected, trace_rows, reference_rows = [], [], [], []
    for scenario, sigma in enumerate((.08, .2)):
        for rep in range(args.reps):
            seed = args.seed + 100000*scenario + 1000*rep
            train, z, s = sample(args.n_train, sigma, seed)
            test, tz, ts = sample(args.n_test, sigma, seed+1)
            np.savez_compressed(args.out / f"data_{scenario}_{rep}.npz", train=train,
                test=test, train_is_tube=z, test_is_tube=tz, train_s=s, test_s=ts)
            reference = GridLikelihood(train, 384)
            reference_fine = GridLikelihood(train, 768)
            for m in getattr(args, "grids", (12, 24, 48, 96)):
                common = dict(sigma_true=sigma, rep=rep, seed=seed, grid=m,
                              n_train=len(train), n_test=len(test))
                candidates = []
                for start, initial in enumerate(STARTS):
                    tic = time.perf_counter()
                    fit, trace = fit_grid(train, m, initial)
                    grad = projected_gradient(fit.x, -fit.jac, BOUNDS)
                    lower, upper = np.asarray(BOUNDS).T
                    row = dict(**common, start=start, selected=False,
                        fit_seconds=time.perf_counter()-tic, optimizer_success=bool(fit.success),
                        message=str(fit.message), iterations=fit.nit, log_likelihood=-fit.fun,
                        projected_gradient=grad, stationary=bool(fit.success and grad <= 1e-5),
                        boundary=bool(np.any(np.minimum(fit.x-lower, upper-fit.x) <= 1e-5)),
                        max_objective_increase=float(max(0., np.diff(trace[:, 0]).max(initial=0.))),
                        mass=expit(fit.x[0]), eta1=fit.x[1], eta2=fit.x[2], sigma=np.exp(fit.x[3]))
                    candidates.append((fit, row))
                    fits.append(row)
                    trace_rows.extend(dict(**common, start=start, iteration=i,
                        negative_mean_log_likelihood=v, projected_gradient=g)
                        for i, (v, g) in enumerate(trace))
                    checkpoint(args.out, "fits", fits)
                    checkpoint(args.out, "traces", trace_rows)
                fit, row = min(candidates, key=lambda item: item[0].fun)
                row["selected"] = True
                theta = fit.x
                model = GridLikelihood(train, m)
                logs, score = model.evaluate(theta)
                ref_logs, ref_score = reference.evaluate(theta)
                fine_logs, fine_score = reference_fine.evaluate(theta)
                h = hessian(model, theta)
                href = hessian(reference, theta)
                hfine = hessian(reference_fine, theta)
                tic = time.perf_counter()
                test_logs = GridLikelihood(test, m).evaluate(theta)[0]
                metrics = dict(**row, heldout_log_score=float(test_logs.mean()),
                    eval_seconds=time.perf_counter()-tic,
                    mass_error=float(expit(theta[0])-.85), eta1_error=theta[1]-1,
                    eta2_error=theta[2]+.6, sigma_error=float(np.exp(theta[3])-sigma),
                    train_log_error_max=float(np.max(np.abs(logs-ref_logs))),
                    train_mean_score_error=float(np.max(np.abs((score-ref_score).mean(axis=0)))),
                    train_hessian_error=float(np.linalg.norm(h-href, ord=2)),
                    hessian_min_eigenvalue=float(np.linalg.eigvalsh(h)[0]),
                    reference_log_disagreement=float(np.max(np.abs(ref_logs-fine_logs))),
                    reference_score_disagreement=float(np.max(np.abs(ref_score-fine_score))),
                    reference_hessian_disagreement=float(np.linalg.norm(href-hfine, ord=2)))
                queries = np.vstack((train[:16], test[:16]))
                a_logs, a_score, status = adaptive(queries, theta)
                b_logs, b_score, status2 = adaptive(queries, theta, "gk15", 1e-11)
                g_logs, g_score = GridLikelihood(queries, m).evaluate(theta)
                fine_query_logs, fine_query_scores = GridLikelihood(queries, 768).evaluate(theta)
                metrics.update(adaptive_success=status["success"] and status2["success"],
                    adaptive_log_disagreement=float(np.max(np.abs(a_logs-b_logs))),
                    adaptive_score_disagreement=float(np.max(np.abs(a_score-b_score))),
                    fine_vs_adaptive_log_error=float(np.max(np.abs(fine_query_logs-b_logs))),
                    fine_vs_adaptive_score_error=float(np.max(np.abs(fine_query_scores-b_score))))
                selected.append(metrics)
                for i in range(len(queries)):
                    reference_rows.append(dict(**common, query=i, split="train" if i<16 else "test",
                        x1=queries[i,0], x2=queries[i,1], grid_log=g_logs[i],
                        continuous_log=a_logs[i], ref_log_disagreement=abs(a_logs[i]-b_logs[i]),
                        grid_score_error=float(np.max(np.abs(g_score[i]-a_score[i]))),
                        **status))
                np.savez_compressed(args.out/f"fit_{scenario}_{rep}_{m}.npz", theta=theta,
                    hessian=h, reference_hessian=href, fine_hessian=hfine)
                checkpoint(args.out, "fits", fits)
                checkpoint(args.out, "selected", selected)
                checkpoint(args.out, "reference_queries", reference_rows)
                print(f"sigma={sigma} rep={rep} M={m} gradient={row['projected_gradient']:.2g}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--n-train", type=int, default=250)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--seed", type=int, default=20262029)
    p.add_argument("--max-seconds", type=float, default=300)
    p.add_argument("--stage", choices=("pilot", "formal"), default="pilot")
    p.add_argument("--grids", nargs="+", type=int, default=[12,24,48,96])
    a = p.parse_args()
    if a.reps < 1 or min(a.n_train, a.n_test) < 20 or a.max_seconds <= 0:
        p.error("Invalid pilot size or budget")
    execute(a, "scripts/run_revision_curved_pilot.py", run, starts=STARTS, bounds=BOUNDS,
            reference_grids=[384,768])
