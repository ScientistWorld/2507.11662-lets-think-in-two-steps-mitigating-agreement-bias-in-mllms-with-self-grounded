# Experiment Overview

## offline_verification_vwa

Tests whether a verifier can distinguish successful from failed agent trajectories on a fixed 46-task AGRB/VisualWebArena subset. The main scientific question is whether the verifier catches failures instead of approving plausible-looking traces by default.

This experiment reports overall correctness, success recall, failure recall, and two skew metrics that quantify approval bias. Together they test the paper's central claim that a better verification procedure should improve failure detection while reducing agreement bias.

## offline_verification_vwa_classifieds

Tests the same offline verification question on the `classifieds` slice of the subset. This slice is useful because it contains many failure cases where agreement bias is especially costly.

The experiment checks whether a verifier keeps catching successful traces while recovering more failed ones and reducing approval skew on `classifieds`.

## offline_verification_vwa_reddit

Tests the offline verification question on the `reddit` slice of the subset. This slice is a separate setting with a different task mix and different balance of successes and failures.

The experiment checks whether the verifier reduces approval bias and improves failure recall on `reddit`, even if success recall shifts.

## offline_verification_vwa_shopping

Tests the offline verification question on the `shopping` slice of the subset. This slice is included to expose where the current open-weight reproduction still struggles.

The experiment uses the same metrics as the aggregate score and helps future agents see whether improvements generalize across domains instead of only helping one part of the benchmark.
