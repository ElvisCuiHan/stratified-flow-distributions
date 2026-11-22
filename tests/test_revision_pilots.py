import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.optimize._numdiff import approx_derivative
from scipy.special import logit
from scipy.stats import norm

from scripts.run_revision_identification_pilot import kernels, fit_mle, target_intervals
from scripts.run_revision_curved_pilot import (
    GridLikelihood, adaptive, basis, curve, sample, rule, fit_grid, hessian, BOUNDS)
from scripts.revision_pilot_common import projected_gradient, identification_seed, append_checkpoint
from scripts.run_revision_pbmc_pilot import (
    READOUTS, candidates, classifier, select_classifier, outer_split)


def test_formal_identification_seeds_are_unique_and_pilot_unchanged():
    seeds = [identification_seed(20261129, n, d, r, "formal")
             for n in (400,1600) for d in range(4) for r in range(200)]
    assert len(set(seeds)) == 1600
    assert identification_seed(20261029, 400, 2, 1) == 20261029+201000


def test_complete_checkpoint_blocks_append_without_duplicate_headers(tmp_path):
    import csv
    append_checkpoint(tmp_path, "fits", [{"method":"MLE", "selected":True},
                                         {"method":"MAP", "prior":.1}])
    append_checkpoint(tmp_path, "fits", [{"method":"MLE", "selected":False},
                                         {"method":"MAP", "prior":.3}])
    with (tmp_path/"fits.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4 and rows[0]["selected"] == "True"


def test_duplicate_mle_retains_group_but_not_arbitrary_weight():
    rng = np.random.default_rng(42)
    x = rng.normal(size=300) + 3*(rng.uniform(size=300) < .5)
    logs = kernels(x, 0)
    a, ga, _ = fit_mle(logs, [.1,.4,.5])
    b, gb, _ = fit_mle(logs, [.4,.1,.5])
    assert a.success and b.success and max(ga,gb) < 1e-6
    np.testing.assert_allclose(a.x[:2].sum(), b.x[:2].sum(), atol=1e-6)
    assert abs(a.x[0]-b.x[0]) > .1
    np.testing.assert_allclose(a.fun,b.fun,atol=1e-10)
    ci = target_intervals(logs,a.x,0,True)
    assert ci[0]["ci_status"] == "available"
    assert ci[1]["ci_status"] == "population_unidentified"
    assert np.isnan(ci[1]["standard_error"])


def test_boundary_does_not_get_regular_interval():
    logs = kernels(np.linspace(-2,4,100), .2)
    rows = target_intervals(logs,np.array([1e-9,.4,.6-1e-9]),.2,True)
    assert all(r["ci_status"] == "boundary" for r in rows)


@pytest.mark.parametrize("m", [12,48])
def test_joint_score_matches_finite_difference(m):
    x = np.random.default_rng(9).normal(size=(20,2))
    model = GridLikelihood(x,m)
    theta = np.array([logit(.8), .7, -.4, np.log(.13)])
    numerical = approx_derivative(lambda t:model.objective(t)[0],theta,method="3-point").ravel()
    np.testing.assert_allclose(model.objective(theta)[1],numerical,atol=2e-7,rtol=1e-5)
    assert np.isfinite(hessian(model,theta)).all()


def test_adaptive_reference_matches_fine_grid_and_numerical_score():
    x = np.array([[-.7,.55],[.1,-.1],[1.5,1.],[-1.2,-.1]])
    theta = np.array([logit(.85),1.,-.6,np.log(.08)])
    logs,scores,status = adaptive(x,theta)
    fine_logs,fine_scores = GridLikelihood(x,384).evaluate(theta)
    assert status["success"]
    np.testing.assert_allclose(logs,fine_logs,atol=2e-9)
    np.testing.assert_allclose(scores,fine_scores,atol=2e-8)
    numerical = approx_derivative(lambda t:adaptive(x,t)[0],theta,method="3-point")
    np.testing.assert_allclose(scores,numerical,atol=2e-7)


def test_continuous_sampler_and_normalized_node_weights():
    x,z,s = sample(20000,.08,20261029)
    assert abs(z.mean()-.85) < .015
    integral,_ = quad_vec(lambda v:np.r_[1.,v]*np.exp(basis(v)@np.array([1.,-.6])),0,1)
    assert abs(s.mean()-integral[1]/integral[0]) < .01
    noise = x[z]-curve(s)
    assert abs(np.mean(noise**2)-.08**2) < .0002
    _,w,b,_ = rule(24)
    weights=w*np.exp(b@np.array([1.,-.6]))
    weights/=weights.sum()
    assert weights.min()>0
    assert weights.sum() == pytest.approx(1.)


def test_curved_fit_reports_monotone_objective_and_stationarity():
    x,_,_ = sample(120,.2,91)
    fit,trace=fit_grid(x,48,np.array([logit(.7),0,0,np.log(.15)]))
    assert fit.success
    assert np.diff(trace[:,0]).max(initial=0) < 1e-10
    assert projected_gradient(fit.x,-fit.jac,BOUNDS) < 1e-5


def test_projected_score_accepts_outward_boundary_gradient_only():
    assert projected_gradient(np.array([0.]),np.array([-2.]),[(0.,1.)]) == 0
    assert projected_gradient(np.array([0.]),np.array([2.]),[(0.,1.)]) == 1


@pytest.mark.parametrize("readout", READOUTS)
def test_readout_candidates_fit_and_choose_inner_loss(readout):
    rng = np.random.default_rng(8)
    x = rng.normal(size=(120,2))
    y = ((x[:,0]**2 + x[:,1]) > .5).astype(int)
    assert len(candidates(readout)) == 4
    spec,rows=select_classifier(readout,x[:90],y[:90],x[90:],y[90:],4)
    assert sum(r["selected"] for r in rows)==1
    chosen=next(r for r in rows if r["selected"])
    assert chosen["validation_log_loss"]==min(r["validation_log_loss"] for r in rows)
    model=classifier(readout,spec,4).fit(x[:90],y[:90])
    p=model.predict_proba(x[90:])
    np.testing.assert_allclose(p.sum(axis=1),1.)
    assert np.isfinite(p).all()


def test_outer_splits_match_original_permutation_protocol():
    a,b=outer_split(2700,20261020)
    assert len(a)==2160 and len(b)==540 and not set(a)&set(b)
    ids=np.random.default_rng(20261020).permutation(2700)
    np.testing.assert_array_equal(a,np.sort(ids[:2160]))
