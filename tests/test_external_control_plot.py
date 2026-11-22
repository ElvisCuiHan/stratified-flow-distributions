import csv
import importlib.util
from pathlib import Path
import statistics

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("external_controls", ROOT / "paper/plot_external_controls.py")
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)


def scores():
    with (ROOT / "paper/evidence/classical/heldout_log_scores.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_paired_gaps_use_all_runs_and_preserve_means():
    raw = scores()
    paired, summary = plot.paired_gaps(raw)
    assert len(paired) == 130
    assert len(summary) == 26
    assert sum(r["status"] == "warning" for r in paired) == sum(r["status"] == "warning" for r in raw)
    for row in summary:
        scenario, method = row["scenario"], row["method"]
        oracle = [float(r["heldout_log_score"]) for r in raw
                  if r["scenario"] == scenario and r["method"] == "Oracle DGP"]
        fitted = [float(r["heldout_log_score"]) for r in raw
                  if r["scenario"] == scenario and r["method"] == method]
        values = [r["log_score_gap"] for r in paired
                  if r["scenario"] == scenario and r["method"] == method]
        assert row["mean_log_score_gap"] == pytest.approx(statistics.mean(oracle) - statistics.mean(fitted))
        assert row["paired_mc_se"] == pytest.approx(statistics.stdev(values) / 5 ** .5)
        assert row["reps"] == 5


def test_pairing_rejects_missing_duplicate_or_mismatched_runs():
    raw = scores()
    with pytest.raises(ValueError, match="Unmatched repetitions"):
        plot.paired_gaps(raw[:1] + raw[2:])
    with pytest.raises(ValueError, match="Duplicate"):
        plot.paired_gaps(raw + [raw[0]])
    raw[1] = dict(raw[1], seed="incorrect")
    with pytest.raises(ValueError, match="metadata"):
        plot.paired_gaps(raw)


def test_nonfinite_scores_not_hidden():
    raw = scores()
    raw[1] = dict(raw[1], heldout_log_score="nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        plot.paired_gaps(raw)


def test_archived_derived_values_match_recount():
    paired, summary = plot.paired_gaps(scores())
    for filename, expected in (("classical_paired_log_score_gaps.csv", paired),
                               ("classical_paired_gap_summary.csv", summary)):
        with (ROOT / "paper/evidence/classical" / filename).open(newline="") as stream:
            saved = list(csv.DictReader(stream))
        assert saved == [{k: str(v) for k, v in row.items()} for row in expected]
