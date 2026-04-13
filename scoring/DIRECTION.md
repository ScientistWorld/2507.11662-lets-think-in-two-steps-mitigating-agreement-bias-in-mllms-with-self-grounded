# Research Direction

## Research Problem
This paper addresses a fundamental challenge in using MLLMs as verifiers for AI agents: **agreement bias**, where MLLM verifiers systematically over-validate agent behavior, judging flawed trajectories as successful at rates far exceeding chance. This undermines applications like self-improvement, online supervision, trajectory filtering, and benchmarking.

## Allowed Direction
The scientist should work on **inference-time verifier improvements** for trajectory judging under the same task format, model family, and evaluation protocol. The target is better failure detection with less approval skew, not a new training regime or a different supervision source.

## Approach Scope
The scientist may:
- Modify prompting, decomposition, or calibration strategies used at inference time
- Change prompt templates, decision structure, or evidence-checking procedures
- Experiment with different ways to structure reasoning over the task and trajectory
- Try alternative output parsing strategies
- Explore lightweight multi-pass or ensemble prompting schemes that still use the same verifier model

The scientist may NOT:
- Replace prompting-based verification with a fundamentally different paradigm such as training a separate reward model
- Use API-based proprietary models (Gemini, GPT-4) as the primary verifier
- Modify the ground-truth labels or evaluation protocol

## Out of Bounds
- Training a neural reward model (rather than a prompting technique)
- Using the oracle/ground-truth during evaluation
- Ensemble with non-LLM verification methods
- Changing the model architecture or fine-tuning the verifier model
- Using the full VisualWebArena/OSWorld environments (must use synthetic data)

The scientist must demonstrate improvement on TNR (failure detection) — the metric most sensitive to agreement bias — using prompting-based methods on the same model.
