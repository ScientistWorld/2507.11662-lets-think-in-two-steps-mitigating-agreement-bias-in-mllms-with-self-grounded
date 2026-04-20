# Evaluation Targets

## offline_verification_vwa
This environment targets the paper's core offline-verification claim on a balanced 46-task AGRB/VisualWebArena subset executed through the paper's official offline pipeline.

- Primary metric: `tnr` (true negative rate / failure recall). Higher is better.
- Constraint metrics: `bias` and `dskew`. Lower is better because the paper's claim is not just better failure detection, but less agreement-biased verification.
- Secondary metrics: `accuracy` and `tpr`.
- Paper anchor: VisualWebArena offline verification comparing a plain verifier against SGV.
- Reproduction setting: the official released offline code, run on a small balanced subset with the same two configurations:
  `1p_no_k` for the baseline verifier and `2p` for SGV.

To improve on this environment, a scientist must increase `tnr` without regressing the constraint metrics into strong over-validation.

Supplementary analysis:
`scoring/domain_scores.json` provides domain-specific diagnostics for `classifieds`, `reddit`, and `shopping`. These slices are informative for future work, but they are not part of the main target contract because `reference.json` only defines the aggregate experiment.
