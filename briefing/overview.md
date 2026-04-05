# Overview

- **Paper ID:** 2507.11662
- **Title:** Let's Think in Two Steps: Mitigating Agreement Bias in MLLMs with Self-Grounded Verification
- **Domain:** AI Agents / MLLM Verification / Computer Use
- **TL;DR:** MLLMs systematically over-validate agent behavior (agreeing with trajectories regardless of correctness). SGV adds a prior-generation step before evaluation, enabling MLLMs to catch more failures without sacrificing success detection.

## Short Summary

This paper identifies a critical failure mode in how Multimodal Large Language Models (MLLMs) serve as verifiers for AI agents: **agreement bias**, where MLLMs judge flawed agent trajectories as successful at rates far exceeding chance. This undermines any application relying on MLLM-based feedback — self-improvement, online supervision, trajectory filtering, or benchmarking.

The paper introduces **Self-Grounded Verification (SGV)**, a zero-shot prompting technique that works in two steps. First, the MLLM generates broad priors about what correct behavior looks like, conditioned only on the task description (not the trajectory). Second, the MLLM evaluates the full trajectory while conditioned on its own self-generated priors. This decoupling allows the MLLM to use its knowledge as an impartial reference rather than rubber-stamping the agent's actions.

## Key Results

- **Offline Verification**: SGV improves failure detection (TNR) by ~20 percentage points over baseline MLLM verifiers, from ~55% to ~76% on VisualWebArena, while reducing systematic over-validation bias by ~15pp.
- **Downstream Impact**: When used for online supervision of a ReAct agent on VisualWebArena, SGV verifiers boost task success rate from 45% to 54% (+9pp, 20% relative improvement). Baseline verifiers provide negligible improvement.
- **Robustness**: SGV works across model families (Gemini, GPT, Qwen, Llama), with and without reasoning/thinking modes, and generalizes to OSWorld and robotic manipulation tasks.
