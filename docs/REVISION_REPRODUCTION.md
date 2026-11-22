# Revision experiments

The frozen design is in `134_revision_formal_contract_20261029.md`, with
model and optimizer definitions in `132_revision_pilot_contract_20261029.md`.
The formal archive is `paper/evidence/revision_formal`. It includes every
fit and initialization, interval availability, numerical reference query,
PBMC prediction, fitted classifier and density/representation parameters.
Public PBMC counts themselves are not included.

## Replay without refitting

```bash
python reproduce.py revision-verify
python reproduce.py revision-figures --out runs/revision-figures
```

Verification checks file integrity, counts all fits, recomputes synthetic
likelihoods and test scores, checks train-only selection, and replays the
saved PBMC density features and classifier predictions. Loading joblib
objects executes their serialization: use this command only for this trusted
package or outputs you generated yourself, never an untrusted run directory.
The numerical environment is recorded in the run configurations.

Use `environment.yml` or the `[reproduce]` installation extra for these
commands. They pin NumPy 2.5.1, SciPy 1.17.1 and scikit-learn 1.9.0 to
the formal archive. The earlier benchmark environment is retained in
`environment-legacy.yml`; it cannot load the newer saved classifiers.

The archive omits redundant private source snapshots and execution logs.
Source is supplied once under `scripts/` and `src/`. Configuration
paths are made relative and file-integrity manifests are regenerated for the
packaged bytes; numerical tables, datasets, fit parameters and predictions are
unchanged. This is a portable archive, not a claim of byte identity for private
administrative metadata.

## Full formal rerun

Provide the cached public 10x filtered PBMC3k tarball explicitly. This command
does not download it. The old outer splits are included for equality checks.

```bash
python scripts/run_revision_formal.py --out runs/formal \
  --raw /path/to/pbmc3k_filtered_gene_bc_matrices.tar.gz \
  --original paper/evidence/revision_original_pbmc --max-seconds 1200
```

The coordinator enforces a single 20-minute total computation/replay budget
and stops rather than silently dropping a study. Runtime varies by hardware;
an incomplete run is not usable as a complete paper reproduction. Use a fresh
directory, retain the execution report and do not pool pilot outputs into the
formal synthetic repetitions. PBMC uses the same 25 splits, not new donors.

The historical `_pilot.py` filenames contain the tested numerical runners;
`--stage formal` activates the formal configuration and separate seeds.
`export_revision_formal.py` regenerates all three new plots, tables and
manuscript macros from the verified formal archive.
