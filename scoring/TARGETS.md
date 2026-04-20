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

## offline_verification_vwa_classifieds
This target measures the same claim on the `classifieds` domain slice from the completed subset run.

- Primary metric: `tnr`.
- Constraint metrics: `bias` and `dskew`.
- Secondary metrics: `accuracy` and `tpr`.
- Current reproduced behavior: SGV is clearly better than the baseline on this slice, so future improvements should retain that failure-detection gain while lowering skew further.

## offline_verification_vwa_reddit
This target measures the same claim on the `reddit` domain slice from the completed subset run.

- Primary metric: `tnr`.
- Constraint metrics: `bias` and `dskew`.
- Secondary metrics: `accuracy` and `tpr`.
- Current reproduced behavior: SGV improves failure recall and sharply reduces skew on this slice, but gives up some success recall.

## offline_verification_vwa_shopping
This target measures the same claim on the `shopping` domain slice from the completed subset run.

- Primary metric: `tnr`.
- Constraint metrics: `bias` and `dskew`.
- Secondary metrics: `accuracy` and `tpr`.
- Current reproduced behavior: SGV regresses on this slice, so this is the clearest target for future improvement.
