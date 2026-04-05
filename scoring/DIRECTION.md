# Research Direction

## Research Problem
This paper addresses a fundamental challenge in using MLLMs as verifiers for AI agents: **agreement bias**, where MLLM verifiers systematically over-validate agent behavior, judging flawed trajectories as successful at rates far exceeding chance. This undermines applications like self-improvement, online supervision, trajectory filtering, and benchmarking.

## Core Contribution
The paper's contribution is **Self-Grounded Verification (SGV)** — a prompting technique that modulates (un)conditional generation to better leverage an MLLM's own knowledge. The key innovation is a **two-step process**:
1. Generate priors about correct behavior, conditioned on task info (NOT trajectory)
2. Evaluate the trajectory, conditioned on self-generated priors

The scientist should work on improving this class of approach: **prompting techniques that address agreement bias in LLM-based verification**.

## Approach Scope
The scientist may:
- Modify the SGV prompting strategy (different prior generation approaches, different conditioning methods)
- Change the prompt templates while preserving the two-step structure
- Experiment with different ways to combine priors and trajectory evaluation
- Try alternative output parsing strategies
- Explore ensemble or multi-prior approaches

The scientist may NOT:
- Replace the SGV approach with a fundamentally different paradigm (e.g., training a separate reward model)
- Use API-based proprietary models (Gemini, GPT-4) as the primary verifier
- Modify the ground-truth labels or evaluation protocol

## Out of Bounds
- Training a neural reward model (rather than a prompting technique)
- Using the oracle/ground-truth during evaluation
- Ensemble with non-LLM verification methods
- Changing the model architecture or fine-tuning the verifier model
- Using the full VisualWebArena/OSWorld environments (must use synthetic data)

The scientist must demonstrate improvement on TNR (failure detection) — the metric most sensitive to agreement bias — using prompting-based methods on the same model.
