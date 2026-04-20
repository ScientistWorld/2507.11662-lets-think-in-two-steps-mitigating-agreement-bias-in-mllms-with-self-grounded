# Experiment Overview

## offline_verification_vwa

Tests whether a verifier can distinguish successful from failed agent trajectories on a fixed 46-task AGRB/VisualWebArena subset. The main scientific question is whether the verifier catches failures instead of approving plausible-looking traces by default.

This experiment reports overall correctness, success recall, failure recall, and two skew metrics that quantify approval bias. Together they test the paper's central claim that a better verification procedure should improve failure detection while reducing agreement bias.

## Supplementary Domain Breakdown

The evaluator also writes [`scoring/domain_scores.json`](/home/user/scoring/domain_scores.json), which breaks the same completed run into `classifieds`, `reddit`, and `shopping` slices. These are supplementary diagnostics rather than part of the strict `scores.json` contract because the paper's `reference.json` only provides an aggregate offline verification anchor.

Those domain diagnostics are still useful for research iteration: they show where SGV already helps and where it still regresses, without breaking the validated aggregate scoring interface.

## prior_diversity_vwa

Tests a narrower follow-up question from the paper's appendix: once SGV is already enabled, what happens if the verifier conditions on three independently sampled priors from the same model family instead of a single prior.

The point of this experiment is not to replace the main claim, but to measure whether extra same-family prior sampling materially changes verifier quality. It helps separate the value of SGV's two-step structure from the value of simply injecting more prior text.
