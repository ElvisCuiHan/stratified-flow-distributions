"""Output and budget helpers for the three frozen revision pilots."""
import os
import csv
import signal
import sys
import time
from pathlib import Path

import numpy as np
from scripts.sfd_validation_common import begin_run, dump_json, finish_run, sha, write_csv

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "docs/132_revision_pilot_contract_20261029.md"


def begin(args, runner, **config):
    import shutil
    formal = getattr(args, "stage", "pilot") == "formal"
    contract = ROOT / "docs/134_revision_formal_contract_20261029.md" if formal else CONTRACT
    begin_run(args.out, dict(vars(args), runner=runner,
        evidence_stage="formal" if formal else "pilot_only", protocol=contract.name, **config))
    files = [CONTRACT, contract, ROOT / "scripts/revision_pilot_common.py"]
    files.extend(ROOT.glob("scripts/*revision_formal*.py"))
    files.extend(ROOT.glob("scripts/audit_revision_pilots.py"))
    files.extend(ROOT.glob("scripts/run_revision_*_pilot.py"))
    files.extend(ROOT.glob("tests/test_revision_pilots.py"))
    files.extend(ROOT.glob("src/flowdistribution/*.py"))
    files.extend(ROOT / "scripts" / name for name in (
        "run_pbmc3k_inductive_validation.py", "run_pbmc3k_fitted_sfd_repeated_diagnostics.py",
        "run_estimated_skeleton_sfd_diagnostics.py", "run_qian_real_stochastic_biology_application.py",
        "run_geometric_baseline_pilot.py", "run_jmlr_density_benchmark.py"))
    for path in files:
        target = args.out / "source_snapshots" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    dump_json(args.out / "revision_sources.json", {
        str(p.relative_to(ROOT)): sha(p) for p in files})


def checkpoint(out, name, rows):
    if rows:
        write_csv(out / (name + ".csv"), rows,
                  fieldnames=sorted(set().union(*(r.keys() for r in rows))))


def append_checkpoint(out, name, rows):
    """Append a complete dataset block; callers finalize selection flags first."""
    path = out / (name + ".csv")
    fields = sorted(set().union(*(r.keys() for r in rows)))
    exists = path.exists()
    if exists:
        with path.open(newline="") as handle:
            assert next(csv.reader(handle)) == fields
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def identification_seed(base, n, scenario, rep, stage="pilot"):
    if stage == "pilot":
        return base + 100000 * scenario + 1000 * rep
    return base + 10000000 * (400, 1600).index(n) + 1000000 * scenario + 1000 * rep


def execute(args, runner, function, **config):
    begin(args, runner, **config)
    started = time.perf_counter()
    def timeout(signum, frame):
        raise TimeoutError("Revision experiment wall-time budget exceeded")
    previous = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, args.max_seconds)
    try:
        function(args)
        state = dict(status="completed", wall_seconds=time.perf_counter() - started)
    except Exception as error:
        state = dict(status="incomplete", wall_seconds=time.perf_counter() - started,
                     error=repr(error))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        dump_json(args.out / "execution.json", state)
        finish_run(args.out)
        print(state, flush=True)


def projected_gradient(theta, gradient, bounds):
    lower, upper = np.asarray(bounds).T
    return float(np.max(np.abs(theta - np.clip(theta + gradient, lower, upper))))
