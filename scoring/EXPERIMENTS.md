# Experiment Overview

## offline_verification_vwa

Tests whether a verifier can correctly distinguish successful agent trajectories from failed ones in an open-ended web-style task setting. The important scientific question is not only whether the verifier recognizes successes, but whether it reliably catches failures instead of rubber-stamping plausible-looking but incorrect behavior.

This experiment reports overall correctness, success recall, failure recall, and two metrics that quantify whether the verifier is systematically skewed toward approving trajectories. Together these metrics test the paper's central claim that a better verifier should improve failure detection while reducing agreement bias. The current minimum reproduction uses a repaired 30-example paired benchmark so each success case has a closely matched failure counterpart.
