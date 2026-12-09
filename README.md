<div align="center">

<img src="docs/assets/banner.png" alt="Stratified Flow Distributions. Branch mass, occupancy and noise, illustrated by Elvis-derived contours and Doraemon-inspired generated observations." width="100%">

**Stratified Flow Distributions: Branch Probabilities and Likelihood Computation**

[![Tests](https://github.com/ElvisCuiHan/stratified-flow-distributions/actions/workflows/tests.yml/badge.svg)](https://github.com/ElvisCuiHan/stratified-flow-distributions/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-267C7C)](LICENSE)

[Paper](paper/sfd_preprint.pdf) · [Reproduce](docs/REPRODUCING.md) · [Figure Index](docs/FIGURES.md) · [Python API](docs/API.md)

Elvis Han Cui · UCLA Biostatistics<br>
Yuhan Evelyn Pan · ShanghaiTech University, School of Information Science and Technology<br>
Lyeutsaon Zhuang Liu · Zhejiang University, College of Environmental and Resource Sciences;<br>
Zhejiang University Alumni Association

</div>

**Fewer points on a branch, or more scatter around it?** A lower density peak
can reflect either. SFD separates a branch's probability, the distribution of
positions along it, and observation noise. Point masses and background density
can coexist with those branches in the same probability law.

This repository contains the Python implementation, an author preprint,
all 16 figures, and frozen per-run evidence. The current manuscript is being
prepared for **Computational Statistics**; it is not an accepted article.

## A Shape Is a Probability Law

<table>
<tr>
<td width="50%" align="center"><b>Elvis: contours to density</b></td>
<td width="50%" align="center"><b>Doraemon and other declared geometries</b></td>
</tr>
<tr>
<td><img src="docs/assets/elvis.png" alt="Elvis-inspired contours, Gaussian-tube density, generated observations, and density surface" width="100%"></td>
<td><img src="docs/assets/doraemon-and-friends.png" alt="Four density surfaces: snowflake, Doraemon-inspired face, maze and ECG-like curve" width="100%"></td>
</tr>
</table>

These are **specified-law illustrations**, not fitted reconstruction results.
The surface height represents density, not an extra observed coordinate.
The Elvis reference photo is not included. Photo-derived and recognizable
character elements have separate [rights notices](THIRD_PARTY_NOTICES.md)
and are not covered by the code license.

<details>
<summary>Doraemon-inspired components and a three-dimensional sample</summary>

![Declared face components and generated observations in three coordinates](docs/assets/doraemon-sample.png)

Here the third axis is an observed coordinate. Curves carry Gaussian tubes;
localized Gaussian blobs remain continuous components.

</details>

## Try It

Use Python 3.12 for the full reproduction environment below. The core
probability library also supports Python 3.10+. Archived PBMC classifiers
require the exact scikit-learn version pinned in the reproduction extra.

```bash
git clone https://github.com/ElvisCuiHan/stratified-flow-distributions.git
cd stratified-flow-distributions
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[reproduce,test]'
python reproduce.py verify
python reproduce.py revision-verify
python reproduce.py smoke --out runs/smoke
```

```python
from flowdistribution import cartoon_face

law = cartoon_face()
x = law.rvs(1000, random_state=42)
log_density = law.logpdf(x, n_grid=64)
membership = law.responsibilities(x, n_grid=64)
```

The package evaluates continuous tube integrals by numerical quadrature.
Use `law.discretize(n_grid=64)` when sampling and density evaluation must
refer to the same finite midpoint approximation. See the [API notes](docs/API.md).

## Actual Fitted-SFD Results

![Pastel-colored held-out density and component-recovery comparisons for five known-skeleton scenarios](docs/assets/fitted-sfd.png)

This comparison fits **component weights only**, with the generating skeleton,
within-branch coordinate laws, and kernel parameters supplied. It uses five
scenarios, 25 repetitions, and 1,000 training / 1,000 test observations.
Bars show one Monte Carlo standard error. It does not establish recovery
of unknown geometry or tube widths.

The other experiments separate mass, position and width changes; perturb
the supplied geometry; and test training-fitted representations on public
PBMC3k data. The PBMC analysis uses overlapping cell splits from one collection,
not independent donors. Classical-distribution and copula comparisons are
controls without a fitted SFD. All are indexed in [Reproducing the Paper](docs/REPRODUCING.md).

## Three Checks Before Interpreting a Branch Probability

| Question | Included evidence | What to inspect |
|:--|:--|:--|
| Is the branch total identifiable? | Fixed-kernel grouped-weight study | Duplicate or nearly duplicate components, interval availability |
| Can noise changes masquerade as mass changes? | Repeated two-arm simulations | Joint fitting versus fixed-kernel controls |
| Is the likelihood numerically resolved? | Curved-branch study | Optimization status and finer-grid evaluation, separately |

The fully nested PBMC comparison is also included. It finds little added
predictive value from SFD odds once Gaussian-mixture memberships are present.
The 25 overlapping splits come from one collection, not 25 independent donors.
[Formal design and replay commands](docs/REVISION_REPRODUCTION.md).

## Reproduction Levels

| Command | Operation | New fits / downloads |
|:--|:--|:--|
| `python reproduce.py verify` | Check archived scores and interval counts | Neither |
| `python reproduce.py revision-verify` | Replay identification, curved-branch and PBMC evidence | Neither |
| `python reproduce.py revision-figures --out runs/revision-figures` | Redraw the three formal-study figures and tables | Neither |
| `python reproduce.py figures --out runs/figures` | Redraw fitted comparison and appendix controls | Neither |
| `Rscript scripts/plot_sfd_evidence.R runs/r-figures` | Redraw three main results figures | Neither |
| `python reproduce.py elvis --out runs/elvis` | Rebuild the Elvis illustration from released contours | Neither |
| `python scripts/generate_repository_banner.py --out runs/banner` | Rebuild the header from released contours and samples | Neither |
| `python reproduce.py smoke --out runs/smoke` | Small deterministic weight-fitting experiment | Fits only |
| `python reproduce.py fit known --out runs/known` | 25-repeat known-skeleton comparison | Long fitting run |
| `python reproduce.py fit mechanism --out runs/mechanism` | 25-repeat mechanism experiment | Long fitting run |
| `python reproduce.py fit geometry --out runs/geometry` | 25-repeat geometry/noise stress test | Long fitting run |
| `python reproduce.py fit pbmc --raw data/pbmc3k.tar.gz --out runs/pbmc` | 25-split PBMC analysis | Fits; raw data required |
| `python reproduce.py paper` | Compile the current working paper with all 16 figures | LaTeX required |

Full runs are opt-in; verification and CI never start them. Frozen scores are
retained independently of new runs. Exact font rendering and numerical
optimization can vary across platforms. The [reference environment](environment.yml)
matches the formal revision studies. Earlier benchmarks used the separately
documented [legacy environment](environment-legacy.yml).

## Repository

```text
src/flowdistribution/   Probability laws, quadrature, fitting utilities
scripts/               Experiment and figure implementations
evidence/              Frozen per-repetition results for main figures
paper/                 Preprint PDF, LaTeX, figure PDFs, checked tables
data/derived/          Released Elvis contour geometry; no reference photo
docs/                  Reproduction guide, figure map, API, source notices
tests/                 Numerical and release-integrity tests
```

## Citation and License

```bibtex
@misc{cui2026sfd,
  author = {Cui, Elvis Han and Pan, Yuhan Evelyn and Liu, Lyeutsaon Zhuang},
  title = {Stratified Flow Distributions: Branch Probabilities and Likelihood Computation},
  year = {2026},
  howpublished = {Preprint and accompanying software},
  url = {https://github.com/ElvisCuiHan/stratified-flow-distributions}
}
```

Original software is [MIT licensed](LICENSE). Author-owned manuscript text
and numerical evidence use CC BY 4.0, subject to the
[material-specific exclusions](THIRD_PARTY_NOTICES.md). Document styles
retain their upstream licenses. The accompanying manuscript is an author
preprint; its publication metadata will be updated when available.
