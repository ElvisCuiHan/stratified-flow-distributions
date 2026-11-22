# Figure-to-Evidence Index

Numbers refer to the Computational Statistics working manuscript. Appendix
figures continue the main-text numbering; all 16 figures are retained.
All archived figure PDFs are in `paper/figures/`.

| Figure | Subject | Reproduction input / implementation |
|--:|:--|:--|
| 1 | Elvis contours, tube density, draws, surface | `python reproduce.py elvis --out runs/elvis`; released `data/derived/elvis_contours.csv` |
| 2 | Snowflake, Doraemon-inspired face, maze, ECG surfaces | `python scripts/generate_3d_density_plot.py`; output `figures/fig_3d_density_panel.pdf`; nonlinear relative density height |
| 3 | Mechanism separation | `Rscript scripts/plot_sfd_evidence.R runs/r-figures`; `evidence/sfd_mechanism_v1/contrasts.csv` |
| 4 | Geometry and noise stress | Same R command; `evidence/sfd_geometry_stress_v1/` |
| 5 | Grouped identification and interval availability | `python reproduce.py revision-figures --out runs/revision-figures`; `paper/evidence/revision_formal/identification_n*/` |
| 6 | Curved-branch integration and width recovery | Same revision command; `paper/evidence/revision_formal/curved/` |
| 7 | Actual weight-only fitted SFD, five scenarios | `python reproduce.py figures --out runs/figures`; `paper/evidence/known_skeleton/` |
| 8 | Fully nested PBMC nonlinear controls | Revision command; `paper/evidence/revision_formal/pbmc/` |
| 9 | Volcano / circle-tube density | `scripts/replay_shape_examples.py`; `volcano_law` and `volcano_pdf` in `generate_sfd_shape_gallery.py` |
| 10 | Projected Fermat-quintic section | Same replay; `fermat_law`, `fermat_projection`; seed 2026102207 |
| 11 | Reference-sample histograms | Same replay; `data/derived/reference_histograms.csv`, three 500-row training subsets |
| 12 | Face example in three observed coordinates | `python scripts/plot_sfd_face_example.py --inputs data/derived/face_3d --out runs/face`; archived generated sample |
| 13 | Geometry-interval coverage | `Rscript paper/plot_geometry_intervals.R paper/evidence/geometry_interval_summary.csv runs/interval-figures` |
| 14 | Earlier PBMC held-out density and marker proxy | R command; `evidence/pbmc_inductive_marker_holdout_v2/` |
| 15 | Classical-distribution paired log-score gaps | `python reproduce.py figures --out runs/figures`; `paper/evidence/classical/heldout_log_scores.csv` |
| 16 | Copula controls | Same Python command; `paper/evidence/copula/` |

Figures 1, 2, 9-12 illustrate declared laws or samples, not fitted-method
evidence. Figures 15-16 include oracle/control baselines but no fitted SFD.
Rendering may differ with fonts, Matplotlib/R versions or PDF backends.

Figure 15 subtracts each method's test log score from the oracle score in
the same scenario, repetition and seed. Bars and labels show the mean gap;
five circles retain the individual repetitions, and whiskers show one
Monte Carlo standard error of the paired differences. Every finite warning
run is retained. Panel-specific vertical scales are explicitly labeled;
no SFD is fitted in this control. Absolute scores remain in the archived
input tables. Figure generation also exports the paired values and summary
as CSV files; matching copies are in `paper/evidence/classical/`.
