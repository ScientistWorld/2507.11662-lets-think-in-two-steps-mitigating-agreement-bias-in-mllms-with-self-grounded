# Evaluation Targets

## offline_verification_vwa
This environment currently targets the paper's core offline-verification claim on a repaired paired substitute dataset.

- Primary metric: `tnr` (true negative rate / failure recall). Higher is better.
- Constraint metrics: `bias` and `dskew`. Lower is better because the paper's claim is not just better failure detection, but less agreement-biased verification.
- Secondary metrics: `accuracy` and `tpr`.
- Paper anchor: VisualWebArena offline verification comparing a plain verifier against a stronger verifier.
- Reproduction setting: the same verifier comparison and metrics, using a 30-trajectory web-only synthetic substitute dataset because the full VisualWebArena environment is out of scope for this budgeted minimum reproduction.

To improve on this environment, a scientist must increase `tnr` without regressing the constraint metrics into strong over-validation.
