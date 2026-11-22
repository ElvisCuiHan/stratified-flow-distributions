#!/usr/bin/env python3
"""Run the approved revision matrix and replay under one global deadline."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=1200)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--original", type=Path, default=Path("paper/evidence/revision_original_pbmc"))
    args = parser.parse_args()
    if not 0 < args.max_seconds <= 1200:
        parser.error("Approved maximum is 1200 seconds")
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONPATH="src:.")
    jobs = [
        ("identification_n400", "identification", ["--n", "400", "--reps", "200", "--seed", "20261129"]),
        ("identification_n1600", "identification", ["--n", "1600", "--reps", "200", "--seed", "20261129"]),
        ("curved", "curved", ["--n-train", "1000", "--n-test", "1000", "--reps", "25",
          "--seed", "20262129", "--grids", "12", "24", "48", "96", "192"]),
        ("pbmc", "pbmc", ["--reps", "25", "--raw", str(args.raw), "--original", str(args.original)]),
        ("audit", None, []),
    ]
    record = dict(budget_seconds=args.max_seconds, jobs=[], status="running")
    def save():
        record["wall_seconds"] = time.monotonic() - started
        (args.out / "batch_execution.json").write_text(json.dumps(record, indent=2)+"\n")
    save()
    for name, study, options in jobs:
        remaining = args.max_seconds - (time.monotonic() - started)
        if remaining <= 10 or record["status"] == "incomplete":
            record["jobs"].append(dict(name=name, status="not_started"))
            record["status"] = "incomplete"
            save()
            continue
        command = ([sys.executable, "scripts/audit_revision_formal.py", "--base", str(args.out)]
                   if study is None else [sys.executable, f"scripts/run_revision_{study}_pilot.py",
                   "--out", str(args.out/name), "--stage", "formal", "--max-seconds", str(remaining-5), *options])
        tic = time.monotonic()
        print(f"START {name}; remaining {remaining:.1f}s", flush=True)
        with (args.out/f"{name}.log").open("w") as log:
            try:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, timeout=remaining-2)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = -9
        record["jobs"].append(dict(name=name, returncode=code,
            status="completed" if code == 0 else "incomplete", seconds=time.monotonic()-tic))
        if code:
            record["status"] = "incomplete"
        save()
        print(record["jobs"][-1], flush=True)
    if all(row["status"] == "completed" for row in record["jobs"]):
        record["status"] = "completed"
    save()
    return 0 if record["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
