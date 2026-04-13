# Experiment Overview

<!-- Do not edit this unless you decide to stop -->

<!--
Describe, at a high level, what each experiment in `scores.json` is trying to
establish.

This file is for future scientist agents. They should be able to read it and
understand what each experiment is about WITHOUT learning the paper's method.

Rules:
- This must correspond EXACTLY to the experiments in `scores.json`
- The section heading for each experiment must be exact experiment name from keys in `scores.json`
- Describe experiment's scientific purpose, not implementation
- Do NOT describe method, architecture, algorithm, loss, or training recipe
- Do NOT include numerical results from paper or your reproduction
- If an experiment is not in `scores.json`, do not list it here

Good examples (shorten version shown, you can make it long to be more detailed, but do not leak the method):

## main_benchmark
Tests whether system achieves paper's primary task objective on main
evaluation benchmark.

## robustness_shift
Tests whether performance holds under distribution shift setting used by
paper's evaluation.

## wrong_key_security
Tests whether protected signal stays unrecoverable when evaluated with
wrong key.

## component_ablation
Tests whether method actaully is where improvement comes from.

Bad examples:
- "Runs 8-layer transformer with contrastive loss and cosine scheduler"
- "Uses paper's memory module to improve retrieval"

Delete this comment block and fill in your actual experiments below.
-->

<!-- This is high-level only. Explain WHAT experiment is trying to show, NOT HOW method works. -->

<!-- The experiment headings here should EXACTLY match the experiment-name keys in your scores.json. -->

## offline_verification_vwa

Tests whether a Multimodal Large Language Model (MLLM) used as a verifier can accurately identify both successful and failed agent trajectories. The key challenge is detecting failures — a verifier that only recognizes successes is not useful for applications like self-improvement, online supervision, and trajectory filtering. This experiment measures how well different prompting strategies (baseline vs. proposed) perform at distinguishing successes from failures on synthetic agent trajectories.

The primary metric is TNR (true negative rate, also called failure recall) — this measures the fraction of ground-truth failures that the verifier correctly identifies as failures. A high TNR is critical because a verifier that rubber-stamps all behavior as successful cannot provide useful feedback to agents.

The experiment also reports:
- Accuracy (overall correctness)
- TPR (true positive rate, success recall)
- Bias (systematic tendency to over-validate)
- dSkew (distribution skewness of predictions)

Lower bias and dSkew indicate the verifier is less prone to agreement bias — the tendency to systematically judge flawed trajectories as successful.
