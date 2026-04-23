# Experiment Overview

## offline_verification_vwa

Tests whether a verifier can distinguish successful from failed agent trajectories on a fixed 46-task AGRB/VisualWebArena subset. The main scientific question is whether the verifier catches failures instead of approving plausible-looking traces by default.

This experiment reports overall correctness, success recall, failure recall, and two skew metrics that quantify approval bias. Together they test the paper's central claim that a better verification procedure should improve failure detection while reducing agreement bias.

## prior_diversity_vwa

Tests whether adding extra prior diversity changes the verifier's behavior on the same fixed AGRB/VisualWebArena subset. The scientific question here is not simple agreement with the paper table, but whether a changed prior setup produces a meaningfully different verification tradeoff on the underlying task-completion labels.

This experiment reports overall correctness, success recall, failure recall, and the same two skew metrics used in the main evaluation. It is meant to expose whether a future method improves or degrades the verification tradeoff when the prior-generation component is altered.
