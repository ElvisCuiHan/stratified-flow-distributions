"""Reflow saved external-density controls without fitting or rescoring."""

import argparse
import csv
import math
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sfd_figure_style import set_sfd_matplotlib_style


PALETTES = {
    "classical": {"Oracle DGP": "#3f6b57", "Gaussian": "#8ecae6", "KDE": "#d9b44a",
                  "GMM-2": "#b7a4df", "GMM-4": "#79b58c", "GMM-8": "#f28e88", "GMM-16": "#8f9aa8"},
    "copula": {"Copula oracle": "#5e8c61", "Gaussian": "#8fb9d6", "KDE": "#d4a85f",
               "GMM-2": "#b59bcf", "GMM-4": "#dc8f70", "GMM-8": "#9cbf88", "GMM-16": "#c7b36d"},
}
SCENARIOS = {
    "classical": [("mvnormal_correlated_10d", "Correlated Gaussian (10D)"),
                  ("student_t_10d", "Student-t (10D)"),
                  ("skew_mixture_10d", "Asymmetric mixture (10D)"),
                  ("gaussian_mixture_20d", "Gaussian mixture (20D)"),
                  ("banana_2d", "Banana transform (2D)")],
    "copula": [("gaussian_copula_lognormal_10d", "Gaussian / lognormal (10D)"),
               ("t_copula_t_margins_10d", "Student-t / Student-t (10D)"),
               ("clayton_copula_gamma_5d", "Clayton / gamma (5D)")],
}


def paired_gaps(rows, family="classical"):
    """Subtract each fitted score from its matched generating-density score."""
    oracle_name = next(iter(PALETTES[family]))
    indexed = {}
    match_fields = ("protocol_version", "scenario_family", "dim", "n_train", "n_test", "seed")
    for row in rows:
        key = (row["scenario"], row["method"], row["rep"])
        if key in indexed:
            raise ValueError(f"Duplicate score record: {key}")
        if not math.isfinite(float(row["heldout_log_score"])):
            raise ValueError(f"Nonfinite score cannot be silently dropped: {key}")
        indexed[key] = row
    paired, summary = [], []
    for scenario, _ in SCENARIOS[family]:
        reference = {rep: row for (name, method, rep), row in indexed.items()
                     if name == scenario and method == oracle_name}
        if len(reference) != 5:
            raise ValueError(f"Expected five oracle repetitions: {scenario}")
        methods = [name for name in PALETTES[family] if name != oracle_name]
        for method in methods:
            selected = {rep: row for (name, model, rep), row in indexed.items()
                        if name == scenario and model == method}
            if not selected and method == "KDE" and scenario != "banana_2d":
                continue
            if selected.keys() != reference.keys():
                raise ValueError(f"Unmatched repetitions: {scenario}, {method}")
            values = []
            for rep in sorted(reference, key=int):
                row, oracle = selected[rep], reference[rep]
                if any(row[field] != oracle[field] for field in match_fields):
                    raise ValueError(f"Unmatched experiment metadata: {scenario}, {method}, {rep}")
                gap = float(oracle["heldout_log_score"]) - float(row["heldout_log_score"])
                values.append(gap)
                paired.append({"scenario": scenario, "method": method, "rep": int(rep),
                               "seed": row["seed"], "oracle_log_score": oracle["heldout_log_score"],
                               "method_log_score": row["heldout_log_score"], "log_score_gap": gap,
                               "status": row["status"]})
            summary.append({"scenario": scenario, "method": method,
                            "mean_log_score_gap": statistics.mean(values),
                            "paired_mc_se": statistics.stdev(values) / math.sqrt(len(values)),
                            "reps": len(values),
                            "warning_reps": sum(r["status"] == "warning" for r in selected.values())})
    return paired, summary


def render_classical(source, out):
    with (source / "evidence/classical/heldout_log_scores.csv").open(newline="") as stream:
        paired, summary = paired_gaps(list(csv.DictReader(stream)))
    for name, rows in (("classical_paired_log_score_gaps", paired),
                       ("classical_paired_gap_summary", summary)):
        with (out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with plt.rc_context():
        set_sfd_matplotlib_style(plt, base_size=8, title_size=9, label_size=8, tick_size=7)
        fig, grid = plt.subplots(2, 3, figsize=(7.2, 4.7), layout="constrained")
        ink = "#39424c"
        for index, (scenario, title) in enumerate(SCENARIOS["classical"]):
            ax = grid.flat[index]
            selected = [row for row in summary if row["scenario"] == scenario]
            upper, lower = 0.0, 0.0
            for x, row in enumerate(selected):
                values = [r["log_score_gap"] for r in paired
                          if r["scenario"] == scenario and r["method"] == row["method"]]
                mean, se = row["mean_log_score_gap"], row["paired_mc_se"]
                upper = max(upper, max(values), mean + se)
                lower = min(lower, min(values), mean - se)
                ax.bar(x, mean, width=.74, color=PALETTES["classical"][row["method"]],
                       edgecolor="white", linewidth=.5, zorder=2)
                # Fixed horizontal offsets reveal all five runs without random jitter.
                ax.scatter([x + offset for offset in (-.22, -.11, 0, .11, .22)], values,
                           s=10, facecolor="white", edgecolor=ink, linewidth=.55, zorder=4)
                ax.errorbar(x, mean, yerr=se, fmt="D", ms=3, color=ink,
                            elinewidth=.9, capsize=2, capthick=.8, zorder=5)
            span = upper - lower
            ax.set_ylim(lower - .03 * span if lower < 0 else 0, upper + .23 * span)
            for x, row in enumerate(selected):
                values = [r["log_score_gap"] for r in paired
                          if r["scenario"] == scenario and r["method"] == row["method"]]
                top = max(max(values), row["mean_log_score_gap"] + row["paired_mc_se"])
                ax.text(x, top + .045 * span, f"{row['mean_log_score_gap']:.3f}",
                        ha="center", va="bottom", fontsize=7, color=ink)
            ax.set_title(f"({chr(97 + index)}) {title}", loc="left", pad=7, fontsize=8.8)
            ax.set_xticks(range(len(selected)), [r["method"] for r in selected],
                          rotation=40, ha="right", rotation_mode="anchor")
            if index in (0, 3):
                ax.set_ylabel("Log-score gap (nats / observation)")
            ax.axhline(0, color=PALETTES["classical"]["Oracle DGP"], lw=1, zorder=3)
            ax.set_axisbelow(True)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.grid(axis="y", color="#e7eaed", linewidth=.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(length=2, width=.5)
        key = grid.flat[-1]
        key.set_axis_off()
        key.legend(handles=[Patch(facecolor="#b7a4df", edgecolor="none", label="Mean paired gap"),
                            Line2D([], [], marker="o", linestyle="none", markersize=3,
                                   markerfacecolor="white", markeredgecolor=ink, label="One repetition (5 total)"),
                            Line2D([], [], marker="D", color=ink, markersize=3,
                                   label="Mean and one MC SE"),
                            Line2D([], [], color=PALETTES["classical"]["Oracle DGP"], lw=1,
                                   label="Generating density: zero")],
                   loc="upper left", bbox_to_anchor=(.02, .95), frameon=False,
                   fontsize=8, labelspacing=.9, handlelength=1.6, borderpad=0)
        key.text(.03, .27, "Lower is better\nPanel-specific vertical scales", fontsize=8,
                 linespacing=1.5, transform=key.transAxes)
        for suffix in ("pdf", "png"):
            fig.savefig(out / f"classical_density_controls.{suffix}", dpi=240)
        plt.close(fig)


def render(source, out, families=None):
    out.mkdir(parents=True, exist_ok=True)
    families = list(SCENARIOS) if families is None else families
    if "classical" in families:
        render_classical(source, out)
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42}):
        for family in families:
            if family == "classical":
                continue
            with (source / "evidence" / family / "benchmark_summary.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            fig, grid = plt.subplots(2 if family == "classical" else 1, 3,
                figsize=(7.2, 4.8 if family == "classical" else 2.65), squeeze=False,
                layout="constrained")
            for index, (name, title) in enumerate(SCENARIOS[family]):
                ax = grid.flat[index]
                selected = [r for r in rows if r["scenario"] == name]
                order = list(PALETTES[family])
                selected.sort(key=lambda r: order.index(r["method"]))
                ax.bar(range(len(selected)), [float(r["mean_heldout_log_score"]) for r in selected],
                       yerr=[float(r["se_heldout_log_score"]) for r in selected],
                       color=[PALETTES[family][r["method"]] for r in selected],
                       edgecolor="white", linewidth=.5,
                       error_kw={"elinewidth": .6, "ecolor": "#344955", "capsize": 1.6})
                ax.set_title(f"({chr(97 + index)}) {title}", loc="left", fontweight="bold", fontsize=8)
                ax.set_xticks(range(len(selected)), [r["method"] for r in selected], rotation=45, ha="right")
                ax.set_ylabel("Test log density")
                ax.set_axisbelow(True)
                ax.grid(axis="y", color="#e6ecee", linewidth=.5)
                ax.spines[["top", "right"]].set_visible(False)
                ax.tick_params(length=2, width=.5)
            if family == "classical":
                grid.flat[-1].set_visible(False)
            for suffix in ("pdf", "png"):
                fig.savefig(out / f"{family}_density_controls.{suffix}", dpi=220)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--family", choices=tuple(SCENARIOS))
    args = parser.parse_args()
    render(Path(__file__).resolve().parent, args.out, [args.family] if args.family else None)
