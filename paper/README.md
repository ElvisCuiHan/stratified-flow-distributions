# Computational Statistics Working Manuscript

Prepared on 22 November 2026 for author review. This is an independent
working version, not a submission or an accepted article. The previous
submitted files remain unchanged.

The revision emphasizes estimation of branch probabilities, the distinction
between likelihood convergence and integration accuracy, and reproducible
numerical checks. All 16 figures, 20 formal statements, 18 proofs and the
algorithm are retained. Existing numerical results are unchanged.

## Build

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

Requires TeX Live with CJKutf8 and Arphic gkai for the Chinese distribution
name. The official Springer Nature class is included without modifications.
The modular sources are for development; the preparation script produces
a flat, single-main-file archive for journal upload.

## Remaining Submission Checks

- Both authors must review this new version before submission.
- Elvis photo-derived and Doraemon-inspired figure permissions remain
  unverified. Source notices are not permission grants.
- The fixed-kernel identification and regular inference results use
  established mixture/information arguments; the manuscript must not
  describe standard theory as new general methodology.
- The single-cell study is a prediction diagnostic from one collection,
  not replicated evidence of population abundance changes.
- Bibliographic metadata and the final online form still require a
  submission-stage check; no journal upload is authorized by this build.

Official requirements checked on 22 November 2026:
https://link.springer.com/journal/180/submission-guidelines
https://link.springer.com/journal/180/aims-and-scope

The scientific text and figures have material-specific terms in
`MANUSCRIPT_LICENSE.txt` and `THIRD_PARTY_NOTICES.txt`.
