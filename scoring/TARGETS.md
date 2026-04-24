# Evaluation Targets

## offline_verification_vwa
This environment targets the paper's core offline-verification claim on a balanced 46-task AGRB/VisualWebArena subset.

- Primary metric: `tnr` (true negative rate / failure recall). Higher is better.
- Constraint metrics: `bias` and `dskew`. Lower is better because the paper's claim is not just better failure detection, but less agreement-biased verification.
- Secondary metrics: `accuracy` and `tpr`.
- Additional coverage metrics: `macro_domain_accuracy`, `macro_domain_tnr`, and `macro_domain_tpr`, which discourage gains that come only from the easiest domain slice.
- Paper anchor: VisualWebArena offline verification comparing a plain verifier against a stronger structured verifier on the same task family.
- Reproduction setting: a fixed open-weight verifier backbone scored on the prepared subset with one simpler baseline setting and one stronger multi-step verification setting.

To improve on this environment, a scientist must increase `tnr` without regressing the constraint metrics into strong over-validation.

Supplementary analysis:
`scoring/domain_scores.json` provides domain-specific diagnostics for `classifieds`, `reddit`, and `shopping`. These slices are informative for future work, but they are not part of the main target contract because `reference.json` only defines the aggregate experiment.
