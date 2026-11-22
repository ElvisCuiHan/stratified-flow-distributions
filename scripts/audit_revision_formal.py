#!/usr/bin/env python3
"""Recount and independently replay all approved formal revision outputs."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
import pandas as pd
from scripts.audit_revision_pilots import verify_manifest, identification, curved, pbmc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--report", type=Path,
                   help="Optional output report; frozen evidence is read-only by default")
    args = p.parse_args()
    checks, seeds = {}, []
    for name, function in [("identification_n400", identification),
                           ("identification_n1600", identification), ("curved", curved), ("pbmc", pbmc)]:
        path = args.base/name
        checks[name] = dict(manifest_files=verify_manifest(path), **function(path))
        if name.startswith("identification"):
            fits = pd.read_csv(path/"fits.csv")
            assert len(fits) == 5600 and checks[name]["datasets"] == 800
            seeds.extend(fits.groupby(["delta","rep"]).seed.first().tolist())
        print(name, "passed", flush=True)
    assert len(seeds) == len(set(seeds)) == 1600
    assert checks["curved"]["fits"] == 750
    assert checks["pbmc"]["readouts"] == 175
    assert checks["pbmc"]["predictions"] == 94500
    checks["unique_identification_seeds"] = len(seeds)
    checks["status"] = "passed"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(checks, indent=2)+"\n")


if __name__ == "__main__":
    main()
