# Experiment Overview

## offline_verification_vwa

Tests whether a verifier can distinguish successful from failed agent trajectories on a fixed 46-task AGRB/VisualWebArena subset. The main scientific question is whether the verifier catches failures instead of approving plausible-looking traces by default.

This experiment reports overall correctness, success recall, failure recall, and two skew metrics that quantify approval bias. Together they test the paper's central claim that a better verification procedure should improve failure detection while reducing agreement bias.
