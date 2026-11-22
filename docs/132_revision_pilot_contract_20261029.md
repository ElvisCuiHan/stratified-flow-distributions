# Three revision pilots: frozen design

Frozen on 2026-10-29 before results. These are workflow/timing pilots, not
paper-facing Monte Carlo evidence. Existing results and submission packages
remain immutable. Formal runs require a separate author-approved budget.

## Shared rules

Use only local synthetic data and the cached public PBMC3k counts. No download.
One numerical thread; sequential jobs; maximum 300 seconds per pilot runner.
Record source snapshots, software versions, seeds, data, all fits/starts,
objective/gradient status, boundary flags, selection decisions, predictions
and wall time. Preserve failures and partial output. Never choose a candidate
using test data. Pilot outcomes cannot change the metric or remove scenarios.
New implementation bugs can be repaired with a documented revision and new
output directory. Tests are separate from timing.

## T04: identification and near-identification

Fixed unit-variance Gaussian kernels with means (-delta/2, delta/2, 3),
true weights (0.2,0.3,0.5), delta in {0,0.05,0.2,1}. Each pilot uses two
replications and n=400. Independent scenario/rep seeds start at 20261029.
Targets: w1+w2 (within-duplicate grouping), w1+w3 (cross-duplicate grouping),
and w1. Fit the unpenalized likelihood by constrained SLSQP from four starts;
keep all starts and select by training likelihood. Report simplex KKT residual,
boundary status, likelihood spread and target spread across near-best starts.
At delta=0, population identification is known analytically; at delta>0 all
three weights are identified. Numerical rank does not redefine this fact.

For interior, stationary fits, report observed-information Wald intervals
only for targets in the information range; use the pseudoinverse for the
identified grouped target at delta=0. Preserve unavailable intervals and their
reason. Never use prior curvature as likelihood information. At each dataset
also fit existing positive-pseudocount Newton MAP (total pseudocount 5) with
reference weights (0.1,0.4,0.5), (0.25,0.25,0.5), (0.4,0.1,0.5). Record the
prior sensitivity without interpreting MAP uniqueness as identification.
Potential formal design: n={400,1600}, 200 repetitions per delta and n,
separate simulation seed base 20261129. Not authorized by this file.

## T05: curved noisy-branch joint fitting

Known curve gamma(s)=(2s-1,0.7 sin(2 pi s)), s in [0,1]. Continuous occupancy
h_eta(s) proportional to exp(eta1(2s-1)+eta2((2s-1)^2-1/3)); eta=(1,-0.6).
Tube mass 0.85; isotropic Gaussian width sigma in {0.08,0.20}; fixed residual
N(0,2.25 I2). Exact rejection sampling of s with a valid analytic envelope;
no finite-node sampling masquerading as continuous truth.
Two pilot repetitions; 250 train and 200 test observations. Seeds start at
20262029. Fit mass, both occupancy coefficients and log width jointly by
L-BFGS-B with analytic scores including the occupancy normalizer derivative.
Use positive Gauss-Legendre grids M={12,24,48,96}, three fixed starts,
mass logit bounds [-4,4], eta bounds [-4,4], width bounds [0.03,0.50],
maxiter=300, ftol=1e-12, gtol=1e-7. Select by training likelihood only.
Stationarity requires projected mean-score infinity norm <=1e-5 in addition
to optimizer success. Record all accepted-iterate objectives and boundaries.

At each selected fit compare log likelihood, score and finite-difference
Hessian with a 384-node rule; cross-check reference against 768 nodes.
Use adaptive Gauss-Kronrod integration on the first 16 training and 16 test
observations, two rules/tolerances, to check continuous normalized density
and scores independently. Keep per-point discrepancies. These are numerical
diagnostics, not rigorous uniform integration-error bounds. Neither test
scores nor reference diagnostics select a fit/grid for this pilot.
Potential formal design: same scenarios, n=1000/1000, 25 repetitions,
grids {12,24,48,96,192}; separate seed base 20262129. Requires approval.

## T06: PBMC nonlinear-feature controls

Use the exact original outer cell splits, marker exclusions, 1000-gene
train-only representation, two PCs, and seeds 20261020+10000*rep. Pilot reps
0 and 1; no reduced cell sample. Retain all marker groups and target rule.
Use the common stratified 75/25 inner split (seed+500). Unlike the old runner,
refit gene selection/scaling/PCA and all density features on the inner fit
subset before inner validation; refit everything on outer training after
selection. This stricter tuning protocol is a new comparison, not a numerical
replacement for the old readout values.

Seven readouts, with four hyperparameter candidates apiece:
1. PCs, linear logistic regression, C={0.01,0.1,1,10}.
2. PCs + KDE log density, same C.
3. PCs + KDE + SFD tube log odds, same C.
4. PCs + KDE + seven GMM-8 memberships, same C.
5. Readout 4 + SFD tube log odds, same C.
6. PCs only, histogram gradient boosting: leaves={7,15}, L2={1,10},
   learning rate 0.1, 100 iterations, no early stopping.
7. PCs only, standardized Nystroem RBF features (64 components),
   gamma={0.1,1}, logistic C={0.1,10}; fixed seeded basis per candidate.

Keep density options and three GMM starts from the existing validation code.
All supervised tuning minimizes inner-validation log loss. Fit scaler/basis
only on inner fit rows; refit on all outer train rows after selection.
Primary metric: outer test log loss, paired by split. Also retain AUROC and
balanced accuracy, per-cell probabilities, selected hyperparameters and all
warnings. Compare added-SFD vs GMM base and each flexible PC-only classifier
vs SFD. Differences across overlapping cell splits describe split variability,
not donor-population uncertainty. No independent labels or donor introduced.
Potential formal design: all 25 original outer splits, unchanged new protocol.

## Integration gate

After pilots: report timings, failures, boundary rates, reference agreement
and preliminary patterns; recommend a costed formal plan. Do not use two
repetitions as evidence of calibrated 95% intervals or superiority. Only
after a completed approved formal run and independent recount may numerical
claims, generated figures, manuscript and anonymous package be updated.

## Implementation repair, before PBMC test scoring

PBMC v1 stopped while saving the first inner-stage density objects: the
existing KDE bandwidth callback cannot be pickled. Preserve v1 and its error.
Version 2 stores numerical density parameters plus training coordinates in NPZ
instead. The fitting, splits, hyperparameter grid and metrics are unchanged.
Supervised fitted readouts remain serializable. Verify numerical replay from
the saved features and density parameters before interpreting v2 results.
