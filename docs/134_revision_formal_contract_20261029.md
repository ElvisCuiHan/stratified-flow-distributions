# Formal revision experiments: frozen execution and extraction

Frozen before formal execution on 2026-10-29. The author approved at most
1200 seconds total for formal computation and numerical verification, followed
by manuscript integration. No downloads, uploads or submission. All model,
optimizer, target, tuning and selection definitions in protocol 132 remain
unchanged. Pilot data are not pooled into synthetic formal results.

## Design

- Identification: delta={0,.05,.2,1}, n={400,1600}, 200 repetitions, four MLE
  starts and three fixed MAP references per dataset: 1600 datasets, 11200 fits.
- Curved joint fit: sigma={.08,.20}, 1000 training and 1000 test observations,
  25 repetitions, grids={12,24,48,96,192}, three starts: 750 fits.
- PBMC: original 25 outer splits, seven readouts, four candidates each:
  700 inner fits and 175 outer fits. All 18 markers excluded from predictors.

Identification seeds are 20261129 + 10000000*sample_size_index +
1000000*scenario_index + 1000*rep. This pre-run change prevents collisions
when increasing the pilot's replication count to 200; sample-size indices
are 0 for 400 and 1 for 1600. Curved seeds are
20262129 + 100000*scenario_index + 1000*rep, plus 1 for test data. PBMC seeds
and original split identities remain unchanged from protocol 132.

## Timing and preservation

One sequential subprocess per sample size/study, one numerical thread.
A monotonic global deadline covers all formal jobs and independent replay.
Each subprocess receives the remaining budget minus shutdown allowance.
The coordinator records exit codes, times and unstarted jobs. No retry with
changed settings or removal of failures. Dataset-level identification
checkpoints append complete blocks rather than rewriting all prior rows;
other studies retain their existing full checkpoints and per-fit artifacts.
All files remain in a new directory; pilots and prior candidates are retained.

## Frozen extraction

Identification: retain all starts, selected weights, prior references, KKT
residuals, boundary indicators and unavailable-interval reasons. Summarize
target bias and RMSE, interval availability, coverage conditional on
availability, and near-best-start spread. No coverage is defined for a
population-unidentified target. Binomial uncertainty is Monte Carlo only;
do not interpret conditional coverage as unconditional calibration.

Curved: summarize errors in mass, occupancy and width by width/grid,
stationarity/boundaries over all starts, and finite-query discrepancies in
log density, mean score and Hessian against independent reference rules.
Report maximum reference disagreement and any adaptive failures. Test data
do not select grids/starts. Numerical agreement is not a uniform certificate.

PBMC: report all seven test log losses, AUROC and balanced accuracy; paired
differences against the SFD and GMM readouts, including added-SFD vs GMM.
Use split standard deviations, not donor-level confidence intervals. All
25 splits reuse the same single public dataset; no independent biological
validation or information beyond the two PCs is claimed.

## Gate

Recount expected rows, check unique synthetic seeds and saved manifests,
replay likelihoods, selected training optima, density features, predictions
and metrics independently. Integrate only verified completed studies.
Preserve incomplete/failed studies and do not describe them as completed.
