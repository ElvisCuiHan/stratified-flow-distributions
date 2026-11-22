#!/usr/bin/env python3
"""T06 pilot: strictly nested, matched PBMC nonlinear-feature controls."""
import argparse
import csv
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import joblib
import numpy as np
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scripts.run_pbmc3k_inductive_validation import (
    predictor_counts, marker_targets, fit_representation, SFD_OPTIONS, MARKERS)
from scripts.run_pbmc3k_fitted_sfd_repeated_diagnostics import DEFAULT_RAW_TARBALL
from scripts.run_qian_real_stochastic_biology_application import read_10x_tarball
from scripts.run_estimated_skeleton_sfd_diagnostics import fit_estimated_sfd
from scripts.sfd_validation_common import fit_reference, logpdf, dump_json, sha
from scripts.revision_pilot_common import checkpoint, execute

READOUTS = ("PCs", "PCs+density", "PCs+density+SFD", "PCs+density+GMM",
            "PCs+density+GMM+SFD", "PCs+boosting", "PCs+RBF")


def outer_split(n, seed):
    ids = np.random.default_rng(seed).permutation(n)
    cut = int(.8*n)
    return np.sort(ids[:cut]), np.sort(ids[cut:])


def build_features(train, other, seed):
    sfd = fit_estimated_sfd(train, "Estimated MST-skeleton SFD", seed=seed,
                            args=argparse.Namespace(**SFD_OPTIONS))
    gmm, gmm_details = fit_reference("GMM-8", train, seed+140)
    kde, kde_details = fit_reference("KDE", train, seed+150)
    output = []
    for x in (train, other):
        density = logpdf(kde, x)[:, None]
        membership = gmm.predict_proba(x)[:, :7]
        odds = logit(np.clip(sfd.responsibilities(x)[:, 0], 1e-6, 1-1e-6))[:, None]
        output.append(dict(zip(READOUTS, [x, np.c_[x,density], np.c_[x,density,odds],
            np.c_[x,density,membership], np.c_[x,density,membership,odds], x, x])))
    details = [dict(method="MST SFD", converged=sfd.converged, n_iter=sfd.iterations,
                    warnings="mass-change stopping; not a joint-stationarity certificate")]
    details += [dict(method="GMM-8", **d) for d in gmm_details]
    details += [dict(method="KDE", **d) for d in kde_details]
    return output, dict(sfd=sfd, gmm=gmm, kde=kde), details


def candidates(readout):
    if readout == "PCs+boosting":
        return [dict(leaves=l, l2=r) for l in (7,15) for r in (1.,10.)]
    if readout == "PCs+RBF":
        return [dict(gamma=g, C=c) for g in (.1,1.) for c in (.1,10.)]
    return [dict(C=c) for c in (.01,.1,1.,10.)]


def classifier(readout, spec, seed):
    logistic = LogisticRegression(C=spec.get("C", 1.), max_iter=2000,
                                  tol=1e-8, random_state=seed)
    if readout == "PCs+boosting":
        return HistGradientBoostingClassifier(loss="log_loss", learning_rate=.1,
            max_iter=100, max_leaf_nodes=spec["leaves"], l2_regularization=spec["l2"],
            early_stopping=False, random_state=seed)
    if readout == "PCs+RBF":
        return make_pipeline(StandardScaler(), Nystroem(kernel="rbf", gamma=spec["gamma"],
            n_components=64, random_state=seed), StandardScaler(), logistic)
    return make_pipeline(StandardScaler(), logistic)


def select_classifier(readout, train, labels, valid, valid_labels, seed):
    rows = []
    for j, spec in enumerate(candidates(readout)):
        tic = time.perf_counter()
        model = classifier(readout, spec, seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(train, labels)
        value = log_loss(valid_labels, model.predict_proba(valid), labels=[0,1])
        rows.append(dict(candidate=j, **spec, validation_log_loss=float(value),
            selected=False, seconds=time.perf_counter()-tic,
            warnings="; ".join(str(w.message) for w in caught)))
    best = min(range(len(rows)), key=lambda j: rows[j]["validation_log_loss"])
    rows[best]["selected"] = True
    return candidates(readout)[best], rows


def save_representation(path, representation, train, other, raw_genes):
    np.savez_compressed(path, genes=raw_genes, mean=representation.mean,
        sd=representation.sd, pca_components=representation.pca.components_,
        pca_mean=representation.pca.mean_, fit_ids=train, evaluation_ids=other)


def save_density_parameters(path, fitted, train):
    sfd, gmm, kde = (fitted[k] for k in ("sfd", "gmm", "kde"))
    np.savez_compressed(path, training_coordinates=train,
        sfd_starts=sfd.skeleton.starts, sfd_ends=sfd.skeleton.ends,
        sfd_lengths=sfd.skeleton.lengths, sfd_sigma=sfd.skeleton.sigma,
        sfd_tube_mass=sfd.tube_mass, sfd_residual_mass=sfd.residual_mass,
        sfd_residual_mean=sfd.residual_mean, sfd_residual_cov=sfd.residual_cov,
        gmm_weights=gmm.weights_, gmm_means=gmm.means_, gmm_covariances=gmm.covariances_,
        kde_scott_multiplier=kde.factor, kde_factor=kde.kde.factor,
        kde_covariance=kde.kde.covariance)


def run(args):
    data = read_10x_tarball(args.raw)
    normalized, predictor_indices, library = predictor_counts(data.matrix, data.gene_symbols)
    valid = np.flatnonzero(library > 0)
    normalized, library = normalized[valid], library[valid]
    labels, available = marker_targets(data.matrix[valid], data.gene_symbols, library)
    dump_json(args.out/"marker_availability.json", available)
    old_splits = {}
    with (args.original/"splits.csv").open() as handle:
        for row in csv.DictReader(handle):
            rep = int(row["rep"])
            if rep < args.reps:
                old_splits.setdefault((rep,row["split"]), []).append(int(row["raw_index"]))
    results, selections, predictions, densities, timings, split_rows = [], [], [], [], [], []
    for rep in range(args.reps):
        tic_rep = time.perf_counter()
        seed = 20261020+10000*rep
        train, test = outer_split(len(valid), seed)
        for name, ids in (("train",train),("test",test)):
            np.testing.assert_array_equal(valid[ids], old_splits[(rep,name)])
        inner, validation = train_test_split(train, test_size=.25, stratify=labels[train],
                                            random_state=seed+500)
        assert set(inner).isdisjoint(validation) and set(train).isdisjoint(test)
        assert set(inner) | set(validation) == set(train)
        for name, ids in (("inner_fit",inner),("inner_validation",validation),("outer_test",test)):
            split_rows.extend(dict(rep=rep, split=name, raw_index=int(valid[i]),
                barcode=data.barcodes[valid[i]], marker_proxy=int(labels[i])) for i in ids)
        checkpoint(args.out, "splits", split_rows)
        stages = {}
        for stage, fit_ids, eval_ids, stage_seed in (
            ("inner",inner,validation,seed+1000), ("outer",train,test,seed)):
            tic = time.perf_counter()
            representation = fit_representation(normalized, fit_ids, 1000, stage_seed)
            xfit = representation.transform(normalized[fit_ids])
            xeval = representation.transform(normalized[eval_ids])
            raw_genes = predictor_indices[representation.genes]
            assert not any(data.gene_symbols[i].upper() in MARKERS for i in raw_genes)
            save_representation(args.out/f"representation_{rep}_{stage}.npz",
                representation, valid[fit_ids], valid[eval_ids], raw_genes)
            features, fitted, detail = build_features(xfit, xeval, stage_seed)
            stages[stage] = features
            densities.extend(dict(rep=rep, stage=stage, **r) for r in detail)
            timings.append(dict(rep=rep, stage=stage, seconds=time.perf_counter()-tic))
            save_density_parameters(args.out/f"density_parameters_{rep}_{stage}.npz", fitted, xfit)
            np.savez_compressed(args.out/f"features_{rep}_{stage}.npz",
                **{f"{j}_{k}":features[j][name] for j in (0,1) for k,name in enumerate(READOUTS)})
            checkpoint(args.out, "density_fits", densities)
            checkpoint(args.out, "timing", timings)
        chosen = {}
        for readout in READOUTS:
            spec, detail = select_classifier(readout, stages["inner"][0][readout], labels[inner],
                stages["inner"][1][readout], labels[validation], seed+500)
            chosen[readout] = spec
            selections.extend(dict(rep=rep, readout=readout, **r) for r in detail)
            checkpoint(args.out, "selection", selections)
        # All readout hyperparameters are frozen before outer labels are scored.
        dump_json(args.out/f"chosen_{rep}.json", chosen)
        rep_results = []
        for readout in READOUTS:
            tic = time.perf_counter()
            model = classifier(readout, chosen[readout], seed+500)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(stages["outer"][0][readout], labels[train])
            fit_seconds = time.perf_counter()-tic
            tic = time.perf_counter()
            probability = model.predict_proba(stages["outer"][1][readout])[:,1]
            eval_seconds = time.perf_counter()-tic
            row = dict(rep=rep, seed=seed, readout=readout, n_train=len(train), n_test=len(test),
                test_positives=int(labels[test].sum()), fit_seconds=fit_seconds,
                eval_seconds=eval_seconds, log_loss=float(log_loss(labels[test], probability)),
                auroc=float(roc_auc_score(labels[test], probability)),
                balanced_accuracy=float(balanced_accuracy_score(labels[test], probability>=.5)),
                warnings="; ".join(str(w.message) for w in caught))
            rep_results.append(row)
            predictions.extend(dict(rep=rep, readout=readout, raw_index=int(valid[i]),
                barcode=data.barcodes[valid[i]], label=int(labels[i]), probability=float(p))
                for i,p in zip(test,probability))
            joblib.dump(model, args.out/f"classifier_{rep}_{READOUTS.index(readout)}.joblib")
        base = {r["readout"]:r["log_loss"] for r in rep_results}
        for row in rep_results:
            row["delta_vs_sfd"] = row["log_loss"]-base["PCs+density+SFD"]
            row["delta_vs_gmm"] = row["log_loss"]-base["PCs+density+GMM"]
        results.extend(rep_results)
        checkpoint(args.out, "results", results)
        checkpoint(args.out, "predictions", predictions)
        timings.append(dict(rep=rep, stage="total_rep", seconds=time.perf_counter()-tic_rep))
        checkpoint(args.out, "timing", timings)
        print(f"PBMC rep={rep} train={len(train)} test={len(test)} completed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--raw", type=Path, default=DEFAULT_RAW_TARBALL)
    p.add_argument("--original", type=Path, default=ROOT/"outputs/pbmc_inductive_marker_holdout_v2")
    p.add_argument("--max-seconds", type=float, default=300)
    p.add_argument("--stage", choices=("pilot", "formal"), default="pilot")
    a = p.parse_args()
    if not 1 <= a.reps <= 25 or a.max_seconds <= 0:
        p.error("Invalid pilot size or budget")
    execute(a, "scripts/run_revision_pbmc_pilot.py", run, raw_sha256=sha(a.raw),
            readouts=READOUTS, sfd_options=SFD_OPTIONS,
            tuning="fully nested representation and density fits; common inner split")
