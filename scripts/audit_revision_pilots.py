#!/usr/bin/env python3
"""Independently recount and replay the frozen T04/T05/T06 pilots."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp, logit
from scipy.stats import gaussian_kde, multivariate_normal, norm
from sklearn.metrics import log_loss, roc_auc_score, balanced_accuracy_score
from scripts.sfd_validation_common import dump_json, sha
from scripts.sfd_figure_style import set_sfd_matplotlib_style


def verify_manifest(path):
    manifest = json.loads((path/"manifest.json").read_text())
    for name, expected in manifest["files"].items():
        assert sha(path/name) == expected, name
    assert json.loads((path/"execution.json").read_text())["status"] == "completed"
    return len(manifest["files"])


def identification(path):
    fits = pd.read_csv(path/"fits.csv")
    targets = pd.read_csv(path/"targets.csv")
    for (delta, rep), rows in fits.groupby(["delta","rep"]):
        scenario = [0.,.05,.2,1.].index(delta)
        x = np.load(path/f"data_{scenario}_{rep}.npz")["x"]
        component = norm.logpdf(x[:,None],[-delta/2,delta/2,3.])
        for row in rows.itertuples():
            weights = np.array([row.w1,row.w2,row.w3])
            assert np.all(weights>0)
            np.testing.assert_allclose(weights.sum(),1.,atol=1e-12)
            ll = logsumexp(component+np.log(weights),axis=1).mean()
            np.testing.assert_allclose(ll,row.log_likelihood,atol=1e-11)
        mle = rows[rows.method == "MLE"]
        selected = mle[mle.selected]
        assert len(selected)==1
        np.testing.assert_allclose(selected.log_likelihood.iloc[0],mle.log_likelihood.max(),atol=1e-12)
    assert targets.query("delta == 0 and target != 'within_group'").ci_status.eq("population_unidentified").all()
    assert targets.query("delta > 0").population_identified.all()
    return dict(fits=len(fits),datasets=fits.groupby(["delta","rep"]).ngroups,
        stationary=int(fits.stationary.sum()),mle_boundary=int(fits.query("method == 'MLE'").boundary.sum()),
        target_rows=len(targets),available_intervals=int(targets.ci_status.eq("available").sum()))


def curved(path):
    fits = pd.read_csv(path/"fits.csv")
    selected = pd.read_csv(path/"selected.csv")
    trace = pd.read_csv(path/"traces.csv")
    config = json.loads((path/"run_parameters.json").read_text())
    expected = 2 * config["reps"] * len(config["grids"])
    assert len(fits)==3*expected and len(selected)==expected
    for key, rows in fits.groupby(["sigma_true","rep","grid"]):
        best = rows[rows.selected]
        assert len(best)==1
        np.testing.assert_allclose(best.log_likelihood.iloc[0],rows.log_likelihood.max(),atol=1e-11)
    for _, rows in trace.groupby(["sigma_true","rep","grid","start"]):
        assert np.diff(rows.negative_mean_log_likelihood).max(initial=0) <= 1e-10
    for row in selected.itertuples():
        scenario = [.08,.2].index(row.sigma_true)
        data = np.load(path/f"data_{scenario}_{row.rep}.npz")
        fit = np.load(path/f"fit_{scenario}_{row.rep}_{row.grid}.npz")
        theta=fit["theta"]
        nodes,w = np.polynomial.legendre.leggauss(row.grid)
        s=(nodes+1)/2
        u=2*s-1
        probability=w/2*np.exp(theta[1]*u+theta[2]*(u*u-1/3))
        probability/=probability.sum()
        centers=np.c_[u,.7*np.sin(2*np.pi*s)]
        components=np.array([multivariate_normal.logpdf(data["test"],mean=c,
            cov=np.exp(2*theta[3])*np.eye(2)) for c in centers]).T
        tube=logsumexp(components+np.log(probability),axis=1)
        residual=multivariate_normal.logpdf(data["test"],mean=np.zeros(2),cov=2.25*np.eye(2))
        value=np.logaddexp(np.log(expit(theta[0]))+tube,np.log(expit(-theta[0]))+residual).mean()
        np.testing.assert_allclose(value,row.heldout_log_score,atol=1e-10)
    assert selected.adaptive_success.all()
    assert selected.adaptive_log_disagreement.max()<1e-7
    assert selected.fine_vs_adaptive_log_error.max()<1e-7
    return dict(fits=len(fits),selected=len(selected),stationary=int(fits.stationary.sum()),
        boundary=int(fits.boundary.sum()),
        reference_log_disagreement=float(selected.reference_log_disagreement.max()),
        fine_vs_adaptive_log_error=float(selected.fine_vs_adaptive_log_error.max()),
        grid_error=selected.groupby("grid").train_log_error_max.max().to_dict())


def density_replay(parameters, features):
    train = parameters["training_coordinates"]
    kde = gaussian_kde(train.T,bw_method=float(parameters["kde_factor"]))
    nodes, weights = np.polynomial.legendre.leggauss(12)
    nodes, weights = (nodes+1)/2,weights/2
    lengths = parameters["sfd_lengths"]
    for split in (0,1):
        x = features[f"{split}_0"]
        density=kde.logpdf(x.T)
        np.testing.assert_allclose(density,features[f"{split}_1"][:,2],atol=1e-10)
        components=np.array([multivariate_normal.logpdf(x,mean=m,cov=c)
            for m,c in zip(parameters["gmm_means"],parameters["gmm_covariances"])]).T
        weighted=components+np.log(parameters["gmm_weights"])
        memberships=np.exp(weighted-logsumexp(weighted,axis=1)[:,None])
        np.testing.assert_allclose(memberships[:,:7],features[f"{split}_3"][:,3:],atol=2e-9)
        terms=[]
        for start,end,length in zip(parameters["sfd_starts"],parameters["sfd_ends"],lengths):
            for s,w in zip(nodes,weights):
                terms.append(np.log(length/lengths.sum()*w)+multivariate_normal.logpdf(x,
                    mean=start+s*(end-start),cov=float(parameters["sfd_sigma"])**2*np.eye(2)))
        tube=logsumexp(terms,axis=0)+np.log(parameters["sfd_tube_mass"])
        residual=multivariate_normal.logpdf(x,mean=parameters["sfd_residual_mean"],
            cov=parameters["sfd_residual_cov"])+np.log(parameters["sfd_residual_mass"])
        prob=expit(tube-residual)
        odds=logit(np.clip(prob,1e-6,1-1e-6))
        np.testing.assert_allclose(odds,features[f"{split}_2"][:,3],atol=2e-9)
        np.testing.assert_allclose(features[f"{split}_4"][:,-1],odds,atol=2e-9)


def require_classifier_version(config):
    import sklearn
    expected = config["runtime"]["sklearn"]
    if sklearn.__version__ != expected:
        raise RuntimeError(
            f"Archived classifiers require scikit-learn {expected}; found "
            f"{sklearn.__version__}. Install the [reproduce] extra or use "
            "environment.yml before replaying the formal PBMC archive.")


def pbmc(path):
    results=pd.read_csv(path/"results.csv")
    predictions=pd.read_csv(path/"predictions.csv")
    selection=pd.read_csv(path/"selection.csv")
    splits=pd.read_csv(path/"splits.csv")
    readouts=["PCs","PCs+density","PCs+density+SFD","PCs+density+GMM",
              "PCs+density+GMM+SFD","PCs+boosting","PCs+RBF"]
    config = json.loads((path/"run_parameters.json").read_text())
    require_classifier_version(config)
    assert len(results)==7*config["reps"] and len(selection)==28*config["reps"]
    for rep in range(config["reps"]):
        inner=np.load(path/f"representation_{rep}_inner.npz")
        outer=np.load(path/f"representation_{rep}_outer.npz")
        assert set(inner["fit_ids"]).isdisjoint(inner["evaluation_ids"])
        assert set(inner["fit_ids"])|set(inner["evaluation_ids"])==set(outer["fit_ids"])
        assert set(outer["fit_ids"]).isdisjoint(outer["evaluation_ids"])
        for stage in ("inner","outer"):
            density_replay(np.load(path/f"density_parameters_{rep}_{stage}.npz"),
                           np.load(path/f"features_{rep}_{stage}.npz"))
        features=np.load(path/f"features_{rep}_outer.npz")
        for j,readout in enumerate(readouts):
            group=predictions[(predictions.rep==rep)&(predictions.readout==readout)]
            row=results[(results.rep==rep)&(results.readout==readout)].iloc[0]
            params=selection[(selection.rep==rep)&(selection.readout==readout)]
            assert len(params)==4 and params.selected.sum()==1
            np.testing.assert_allclose(params[params.selected].validation_log_loss.iloc[0],
                                       params.validation_log_loss.min(),atol=1e-12)
            labels=group.label.to_numpy()
            probs=group.probability.to_numpy()
            np.testing.assert_allclose(log_loss(labels,probs),row.log_loss,atol=1e-12)
            np.testing.assert_allclose(roc_auc_score(labels,probs),row.auroc,atol=1e-12)
            np.testing.assert_allclose(balanced_accuracy_score(labels,probs>=.5),row.balanced_accuracy,atol=1e-12)
            model=joblib.load(path/f"classifier_{rep}_{j}.joblib")
            np.testing.assert_allclose(model.predict_proba(features[f"1_{j}"])[:,1],probs,atol=1e-12)
            matching=splits[(splits.rep==rep)&(splits.split=="outer_test")]
            np.testing.assert_array_equal(group.raw_index,matching.raw_index)
            np.testing.assert_array_equal(labels,matching.marker_proxy)
    return dict(readouts=len(results),candidates=len(selection),predictions=len(predictions),
        saved_density_and_classifier_replays="passed",
        mean_log_loss=results.groupby("readout").log_loss.mean().to_dict(),
        mean_delta_vs_gmm=results.groupby("readout").delta_vs_gmm.mean().to_dict())


def plot(base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator
    from matplotlib.lines import Line2D
    set_sfd_matplotlib_style(plt)
    colors=["#74A9CF","#D98DA6","#90B77D","#B39BCC","#D7B969","#72B5B2","#8999AE"]
    fig, axes=plt.subplots(1,3,figsize=(13.1,4.1),gridspec_kw={"width_ratios":[1,1,1.35]})
    fits=pd.read_csv(base/"identification_v1/fits.csv")
    duplicate=fits.query("delta == 0 and method == 'MLE'")
    ax=axes[0]
    for rep, group in duplicate.groupby("rep"):
        ax.plot(group.start,group.w1+group.w2,"o-",color=colors[rep],label=f"Group mass, rep {rep+1}")
        ax.plot(group.start,group.w1,"s--",color=colors[rep],alpha=.8,label=f"Weight 1, rep {rep+1}")
    ax.set(xlabel="Initialization",ylabel="Estimated probability",xticks=[0,1,2,3],ylim=(0,.65))
    ax.set_title("(a) Identified group, aliased weights",loc="left")
    ax.legend(fontsize=7,frameon=False,loc="lower right")
    selected=pd.read_csv(base/"curved_v1/selected.csv")
    ax=axes[1]
    for index,((sigma,rep), group) in enumerate(selected.groupby(["sigma_true","rep"])):
        ax.loglog(group.grid,group.train_log_error_max,"o-",color=colors[index],
                  label=f"Width {sigma:g}, rep {rep+1}")
    ax.set(xlabel="Quadrature nodes",ylabel="Max. training log-density error",xticks=[12,24,48,96])
    ax.set_xticklabels([12,24,48,96])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_title("(b) Convergence is not integration accuracy",loc="left")
    ax.legend(fontsize=7,frameon=False,loc="lower left")
    results=pd.read_csv(base/"pbmc_v2/results.csv")
    ax=axes[2]
    order=["PCs","PCs+density","PCs+density+SFD","PCs+density+GMM",
           "PCs+density+GMM+SFD","PCs+boosting","PCs+RBF"]
    labels=["Linear PCs","+ density","+ SFD odds","+ GMM memberships",
            "+ GMM + SFD","Boosted PCs","RBF PCs"]
    for j,name in enumerate(order):
        values=results[results.readout==name].sort_values("rep").log_loss
        ax.plot(values,[j,j],"-",color=colors[j],lw=1)
        for rep,value in enumerate(values):
            ax.scatter(value,j,s=29,marker=["o","s"][rep],color=colors[j],edgecolor="#333333",linewidth=.35)
    ax.set(yticks=range(7),yticklabels=labels,xlabel="Outer-test log loss (lower is better)")
    ax.invert_yaxis()
    ax.set_title("(c) PBMC: two matched cell splits",loc="left")
    ax.legend(handles=[Line2D([],[],color="#666666",marker="o",linestyle="",label="Split 1"),
                       Line2D([],[],color="#666666",marker="s",linestyle="",label="Split 2")],
              loc="lower right",frameon=False,fontsize=7)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Revision pilots: workflow checks, not confirmatory results",fontsize=12)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(base/"pilot_overview.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=ROOT/"outputs/revision_pilots_20261029")
    a=p.parse_args()
    checks={}
    for name,function in (("identification_v1",identification),("curved_v1",curved),("pbmc_v2",pbmc)):
        path=a.base/name
        files=verify_manifest(path)
        checks[name]=dict(manifest_files=files,**function(path),
                         **json.loads((path/"execution.json").read_text()))
    dump_json(a.base/"audit_summary.json",checks)
    plot(a.base)
    print(json.dumps(checks,indent=2))
