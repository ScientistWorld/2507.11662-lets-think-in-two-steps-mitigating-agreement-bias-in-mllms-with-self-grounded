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

The gym scores verifiers on 120 held-out trajectories of the paper's own VisualWebArena agent
(Gemini-2.5-Flash, 30-step budget), labelled with the paper's corrected oracle (48 more
trajectories form the visible train split). The reference runs the paper's official SGV
pipeline (ternary scale, chain-of-thought, set-of-marks screenshots) with the open-weight
Qwen2.5-VL-32B-Instruct (bf16, greedy) in place of the paper's API models. On the hidden test
SGV versus the same verifier without the prior step: TNR 65.0 vs 51.7, |bias| 4.2 vs 17.5,
dSkew 0.7 vs 11.1, TPR 73.3 vs 86.7, balanced accuracy 69.2 vs 69.2 (train: 68.8 vs 58.3).
The paper's agreement-bias reduction reproduces; its accuracy gain does not on the test split.
