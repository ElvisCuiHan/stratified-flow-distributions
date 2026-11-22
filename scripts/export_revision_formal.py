#!/usr/bin/env python3
"""Recount completed revision evidence and export paper tables and figures."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

READOUTS = ["PCs", "PCs+density", "PCs+density+SFD", "PCs+density+GMM",
            "PCs+density+GMM+SFD", "PCs+boosting", "PCs+RBF"]
LABELS = ["Linear PCs", "+ KDE density", "+ SFD odds", "+ GMM memberships",
          "+ GMM + SFD", "Boosted PCs", "RBF PCs"]
COLORS = ["#77A8C9", "#CE88A0", "#85AC78", "#AA91C0", "#D1AE61", "#64A8A0", "#7D899F"]


def summarize(base):
    assert json.loads((base/"audit_summary.json").read_text())["status"] == "passed"
    targets = pd.concat([pd.read_csv(base/f"identification_n{n}/targets.csv") for n in (400,1600)])
    fits = pd.concat([pd.read_csv(base/f"identification_n{n}/fits.csv") for n in (400,1600)])
    assert len(targets) == 4800 and len(fits) == 11200
    rows = []
    for (n, delta, target), g in targets.groupby(["n_train","delta","target"]):
        valid = g[g.ci_status == "available"]
        k, m = int(valid.covered.sum()), len(valid)
        p = k/m if m else np.nan
        z = 1.96
        center = (p+z*z/(2*m))/(1+z*z/m) if m else np.nan
        half = z*np.sqrt(p*(1-p)/m+z*z/(4*m*m))/(1+z*z/m) if m else np.nan
        rows.append(dict(n=n,delta=delta,target=target,repetitions=len(g),
            bias=g.error.mean(),rmse=np.sqrt(np.mean(g.error**2)),
            available=m,covered=k,conditional_coverage=p,coverage_low=center-half,
            coverage_high=center+half,availability=m/len(g),
            max_start_spread=g.near_best_start_spread.max(),
            boundary=int(g.ci_status.eq("boundary").sum()),
            nonstationary=int(g.ci_status.eq("nonstationary").sum())))
    identification = pd.DataFrame(rows)
    priors = fits[fits.method == "MAP_prior_sensitivity"].groupby(["n_train","delta","rep"]).w1.agg(lambda x:x.max()-x.min())
    prior = priors.groupby(["n_train","delta"]).agg(["mean","max"]).reset_index()
    selected = pd.read_csv(base/"curved/selected.csv")
    curved_fits = pd.read_csv(base/"curved/fits.csv")
    assert len(selected) == 250 and len(curved_fits) == 750
    rows = []
    for (sigma, grid), g in selected.groupby(["sigma_true","grid"]):
        rows.append(dict(sigma=sigma,grid=grid,repetitions=len(g),
            mass_rmse=np.sqrt(np.mean(g.mass_error**2)),
            eta1_rmse=np.sqrt(np.mean(g.eta1_error**2)),
            eta2_rmse=np.sqrt(np.mean(g.eta2_error**2)),
            sigma_rmse=np.sqrt(np.mean(g.sigma_error**2)),sigma_bias=g.sigma_error.mean(),
            log_error=g.train_log_error_max.max(),score_error=g.train_mean_score_error.max(),
            hessian_error=g.train_hessian_error.max(),
            log_score=g.heldout_log_score.mean(),stationary=int(g.stationary.sum()),
            boundary=int(g.boundary.sum())))
    curved = pd.DataFrame(rows)
    results = pd.read_csv(base/"pbmc/results.csv")
    assert len(results) == 175
    rows = []
    for name, label in zip(READOUTS,LABELS):
        g = results[results.readout == name]
        rows.append(dict(readout=name,label=label,repetitions=len(g),
            log_loss=g.log_loss.mean(),split_sd=g.log_loss.std(ddof=1),
            auroc=g.auroc.mean(),balanced_accuracy=g.balanced_accuracy.mean(),
            delta_vs_gmm=g.delta_vs_gmm.mean(),delta_vs_gmm_sd=g.delta_vs_gmm.std(ddof=1),
            delta_vs_sfd=g.delta_vs_sfd.mean()))
    pbmc = pd.DataFrame(rows)
    return identification, prior, curved, pbmc, selected, results, fits, curved_fits


def export(base, out):
    out.mkdir(parents=True,exist_ok=True)
    ident, prior, curved, pbmc, selected, results, fits, curved_fits = summarize(base)
    for name, table in [("identification",ident),("prior_sensitivity",prior),("curved",curved),("pbmc",pbmc)]:
        table.to_csv(out/f"{name}_summary.csv",index=False,float_format="%.12g")
    macros = {}
    for n in (400,1600):
        g = ident[(ident.n==n)&(ident.delta==0)&(ident.target=="within_group")].iloc[0]
        suffix = "Small" if n==400 else "Large"
        macros[f"RevGroupCoverage{suffix}"] = f"{int(g.covered)}/{int(g.available)}"
        macros[f"RevGroupRMSE{suffix}"] = f"{g.rmse:.4f}"
        g = ident[(ident.n==n)&(ident.delta==.05)&(ident.target=="first_weight")].iloc[0]
        macros[f"RevWeakAvailable{suffix}"] = f"{int(g.available)}/200"
    for grid in (12,96,192):
        v = selected[selected.grid==grid].train_log_error_max.max()
        exponent = int(np.floor(np.log10(v)))
        macros[f"RevGrid{ {12:'Coarse',96:'Fine',192:'Finest'}[grid] }"] = f"{v/10**exponent:.2f}\\times10^{{{exponent}}}"
    for name,key in zip(READOUTS,["PC","Density","SFD","GMM","GMMSFD","Boost","RBF"]):
        macros[f"RevLoss{key}"] = f"{pbmc[pbmc.readout==name].log_loss.iloc[0]:.4f}"
    extra = pbmc[pbmc.readout=="PCs+density+GMM+SFD"].iloc[0]
    macros["RevAddedSFD"] = f"{extra.delta_vs_gmm:.4f}"
    macros["RevAddedSFDSD"] = f"{extra.delta_vs_gmm_sd:.4f}"
    macros["RevCurvedStationary"] = str(int(curved_fits.stationary.sum()))
    macros["RevCurvedBoundary"] = str(int(curved_fits.boundary.sum()))
    (out/"revision_macros.tex").write_text("% Generated from verified formal results.\n"+
        "".join(f"\\newcommand{{\\{key}}}{{{value}}}\n" for key,value in macros.items()))
    lines = [r"\begin{longtable}{@{}rrlrrrr@{}}",
        r"\caption{Fixed-kernel targets over 200 repetitions per setting. Availability is the number of reported 95\% intervals; coverage is conditional on availability. Dashes omit recovery errors and intervals for population-unidentified targets.}\label{tab:revision-identification}\\",
        r"\toprule $n$ & $\delta$ & Target & RMSE & Available & Covered & Boundary \\\midrule\endfirsthead",
        r"\toprule $n$ & $\delta$ & Target & RMSE & Available & Covered & Boundary \\\midrule\endhead"]
    names={"within_group":r"$w_1+w_2$","cross_group":r"$w_1+w_3$","first_weight":r"$w_1$"}
    for r in ident.itertuples():
        cov = f"{r.covered}/{r.available}" if r.available else "--"
        rmse = "--" if r.delta == 0 and r.target != "within_group" else f"{r.rmse:.4f}"
        lines.append(f"{r.n} & {r.delta:g} & {names[r.target]} & {rmse} & {r.available} & {cov} & {r.boundary} \\")
        lines[-1] += "\\"
    lines.extend([r"\bottomrule\end{longtable}",r"\begin{table}[!htbp]\centering\small",
        r"\caption{Joint curved-branch recovery: RMSE over 25 repetitions, with mass $\pi$, occupancy coefficients $\eta_1,\eta_2$, and width $\sigma$. The final columns are maximum training-query errors against 384-node evaluation at the same fitted parameters.}\label{tab:revision-curved}",
        r"\begin{tabular}{@{}rrrrrrrr@{}}\toprule",
        r"$\sigma_0$ & $M$ & $\pi$ & $\eta_1$ & $\eta_2$ & $\sigma$ & Log density & Mean score \\\midrule"])
    for r in curved.itertuples():
        lines.append(f"{r.sigma:.2f} & {r.grid} & {r.mass_rmse:.4f} & {r.eta1_rmse:.3f} & {r.eta2_rmse:.3f} & {r.sigma_rmse:.4f} & {r.log_error:.1e} & {r.score_error:.1e} "+r"\\")
    lines.extend([r"\bottomrule\end{tabular}\end{table}", r"\begin{table}[!htbp]\centering\small",
        r"\caption{Fully nested PBMC readouts on the same 25 outer cell splits. Parentheses give split standard deviations, not donor-level standard errors. $\Delta$ is paired test log loss relative to the GMM-membership readout.}\label{tab:revision-pbmc}",
        r"\begin{tabular}{@{}lrrrr@{}}\toprule Readout & Log loss (SD) & AUROC & Balanced acc. & $\Delta$ \\\midrule"])
    for r in pbmc.itertuples():
        lines.append(f"{r.label} & {r.log_loss:.4f} ({r.split_sd:.4f}) & {r.auroc:.4f} & {r.balanced_accuracy:.4f} & {r.delta_vs_gmm:+.4f} "+r"\\")
    lines.extend([r"\bottomrule\end{tabular}\end{table}"])
    (out/"revision_tables.tex").write_text("\n".join(lines)+"\n")
    diagnostics=dict(mle_stationary=int(fits.query("method == 'MLE'").stationary.sum()),
        mle_fits=6400,map_stationary=int(fits.query("method != 'MLE'").stationary.sum()),
        curved_stationary=int(curved_fits.stationary.sum()),curved_boundary=int(curved_fits.boundary.sum()),
        reference_log=float(selected.reference_log_disagreement.max()),
        reference_score=float(selected.reference_score_disagreement.max()),
        reference_hessian=float(selected.reference_hessian_disagreement.max()),
        adaptive_log=float(selected.fine_vs_adaptive_log_error.max()),
        adaptive_score=float(selected.fine_vs_adaptive_score_error.max()))
    (out/"summary.json").write_text(json.dumps(diagnostics,indent=2)+"\n")
    figures(ident, curved, results, out)
    print(json.dumps(diagnostics,indent=2))


def figures(ident, curved, results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Serif","font.size":9,"axes.titlesize":10,
        "axes.labelsize":9,"legend.fontsize":8,"pdf.fonttype":42,"ps.fonttype":42,
        "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6})
    def save(fig,name):
        fig.tight_layout(w_pad=2)
        fig.savefig(out/f"{name}.pdf",bbox_inches="tight",metadata={"Author":"","Creator":"Matplotlib"})
        fig.savefig(out/f"{name}.png",bbox_inches="tight",dpi=180)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,2.8))
    for i,n in enumerate((400,1600)):
        for j,target in enumerate(("within_group","first_weight")):
            g=ident[(ident.n==n)&(ident.target==target)].sort_values("delta")
            label=f"{'Group mass' if j==0 else 'Weight 1'}, n={n}"
            axes[1].plot(range(4),g.availability,marker="os"[j],ls=["-","--"][j],color=COLORS[i],label=label)
            if j:
                g=g[g.delta>0]
            axes[0].plot([list((0,.05,.2,1)).index(x) for x in g.delta],g.rmse,
                marker="os"[j],ls=["-","--"][j],color=COLORS[i],label=label)
    for ax in axes:
        ax.set(xticks=range(4),xticklabels=["0","0.05","0.2","1"],xlabel=r"Kernel separation $\delta$")
    axes[0].set(ylabel="Target RMSE",yscale="log",title="(a) Group and individual recovery")
    axes[1].set(ylabel="Fraction with a regular interval",ylim=(-.04,1.05),title="(b) Interval availability")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center",
               bbox_to_anchor=(.5,-.17), ncol=2, fontsize=8)
    save(fig,"revision_identification")
    fig,axes=plt.subplots(1,2,figsize=(8,2.8))
    for i,sigma in enumerate((.08,.2)):
        g=curved[curved.sigma==sigma].sort_values("grid")
        axes[0].loglog(g.grid,g.log_error,"o-",color=COLORS[i],label=f"Width {sigma:.2f}")
        axes[1].plot(g.grid,g.sigma_rmse,"o-",color=COLORS[i],label=f"Width {sigma:.2f}")
    for ax in axes:
        ax.set(xscale="log",xticks=[12,24,48,96,192],xticklabels=[12,24,48,96,192],xlabel="Quadrature nodes")
        from matplotlib.ticker import NullLocator
        ax.xaxis.set_minor_locator(NullLocator())
        ax.legend(frameon=False)
    axes[0].set(ylabel="Maximum log-density error",title="(a) Integration at fitted parameters")
    axes[1].set(ylabel="Width RMSE",title="(b) Recovery of continuous width")
    save(fig,"revision_curved")
    fig,axes=plt.subplots(1,2,figsize=(8,3.1),gridspec_kw={"width_ratios":[1.25,1]})
    for j,name in enumerate(READOUTS):
        g=results[results.readout==name].sort_values("rep")
        jitter=np.linspace(-.14,.14,len(g))
        for ax,col in zip(axes,("log_loss","delta_vs_gmm")):
            ax.scatter(g[col],j+jitter,s=10,alpha=.6,color=COLORS[j],linewidths=0)
            ax.scatter(g[col].mean(),j,s=35,marker="D",color=COLORS[j],edgecolor="#333333",linewidth=.4)
    axes[0].set(yticks=range(7),yticklabels=LABELS,xlabel="Test log loss",title="(a) All 25 cell splits")
    axes[1].set(yticks=range(7),yticklabels=[],xlabel="Paired change from GMM",title="(b) Added value and flexible controls")
    axes[1].axvline(0,color="#777777",lw=.7,ls="--",zorder=0)
    for ax in axes: ax.invert_yaxis()
    save(fig,"revision_pbmc")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    export(a.base,a.out)
