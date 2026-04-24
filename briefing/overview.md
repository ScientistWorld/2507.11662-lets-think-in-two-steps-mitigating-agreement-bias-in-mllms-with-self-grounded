# Overview

- **Paper ID:** 2507.11662
- **Title:** Let's Think in Two Steps: Mitigating Agreement Bias in MLLMs with Self-Grounded Verification
- **Domain:** AI Agents / MLLM Verification / Computer Use
- **TL;DR:** MLLMs systematically over-validate agent behavior. SGV adds a prior-generation step before evaluation so the verifier judges a trajectory against its own task-grounded expectations instead of simply agreeing with the agent trace.

## Short Summary

This paper identifies a failure mode in MLLM-based verifiers for agent trajectories: **agreement bias**. A plain verifier sees a trajectory and tends to approve it even when the agent actually failed, which especially hurts failure detection.

The proposed fix is **Self-Grounded Verification (SGV)**. SGV first asks the verifier to generate task-grounded expectations without seeing the full trajectory, then asks it to judge the trajectory while conditioning on those self-generated expectations. The claim is that this two-step computation improves failure detection and reduces approval skew.

## Key Results

- **Offline Verification**: On VisualWebArena, the paper reports SGV improving TNR from `55` to `76` and accuracy from `68` to `80`, while reducing bias from `27` to `12`.
- **Downstream Impact**: In online supervision, the paper reports VisualWebArena task success improving from `45` to `54` when SGV-based feedback is used.
- **Robustness**: The paper evaluates SGV across multiple model families and also reports gains on OSWorld and robotic manipulation.

## Reproduction Status

This workspace packages the paper's official offline SGV pipeline and a balanced 46-task AGRB/VisualWebArena subset for a faithful local run. The scored verifier backbone is the open-weight substitute `Qwen/Qwen2.5-VL-3B-Instruct`. On the completed packaged subset outputs, SGV improves failure recall and reduces approval skew enough to justify `core_claim_plus`. The final scored aggregates are `accuracy/tpr/tnr/bias/dskew = 71.7/82.6/60.9/10.9/4.8` for SGV versus `63.0/95.7/30.4/32.6/30.0` for the no-SGV baseline.
