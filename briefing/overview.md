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

This workspace now packages the paper's official offline pipeline and a balanced 46-task AGRB/VisualWebArena subset for a faithful local run. The current open-weight substitute model is `Qwen/Qwen2.5-VL-3B-Instruct`. On the current real subset outputs, SGV improves failure recall and reduces approval skew enough to justify `core_claim`, with a clean rerun at a higher token cap queued as the next refinement step.
