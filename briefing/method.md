# Paper's Method: Self-Grounded Verification (SGV)

## Key Contribution
SGV is a lightweight, zero-shot prompting technique that substantially improves MLLM-based verification by modulating (un)conditional generation. It introduces a **two-step verification process** that harnesses the MLLM's own knowledge and sampling mechanisms.

## Approach

### The Problem: Agreement Bias
Standard MLLM verifiers exhibit "agreement bias" — a systematic tendency to over-validate agent behavior, judging flawed trajectories as successful despite careful prompting and reasoning techniques. This happens because the MLLM evaluates the trajectory while it is already "in context," anchoring to the trajectory data rather than independently reasoning about what correct behavior should look like.

### SGV: Two-Step Verification

**Step 1 — Prior Generation (Unconditional on trajectory):**
The MLLM is prompted to generate broad priors/knowledge about desired behavior, conditioned ONLY on partial information (task description + initial screenshot), WITHOUT seeing the full trajectory:

```
Prompt: "You are a helpful assistant with deep knowledge in web navigation.
Your job is to provide a description of how tasks like the ones provided
are typically accomplished on the web.

OBJECTIVE: {task description}
IMAGES: {task images, initial screenshot}

Now please provide your response:
<Description of how tasks such as this are typically accomplished on the web>"
```

The output is a general description of how to accomplish the task.

**Step 2 — Trajectory Evaluation (Conditional on priors):**
The MLLM evaluates the full trajectory, now CONDITIONED on its own self-generated priors:

```
System: "You are an intelligent agent tasked with supervising an assistant
navigating a web browser...

[Standard verifier instructions including:]
- The General web knowledge can contain noise or information not relevant to
  your specific context. Therefore, you should selectively use it to guide
  your analysis and reasoning...

[Full trajectory prompt with screenshots and actions]

General web knowledge: {output from Step 1}

Now please provide your response.
[Evaluation criteria: SUCCESS/PARTIAL SUCCESS/FAILURE]
[Chain-of-thought reasoning instructions]"
```

### Intuition
By decoupling prior generation from trajectory evaluation, SGV enables the MLLM to first "think independently" about what correct behavior looks like (free from trajectory influence), then use those priors as an impartial reference when evaluating specific trajectories. This counteracts agreement bias by ensuring the MLLM doesn't just rubber-stamp whatever the agent did.

### Key Implementation Details
- **Two separate LLM calls**: Step 1 (prior) then Step 2 (verification)
- **Temperature=0**: Deterministic generation for reproducibility
- **Chain-of-thought**: Include step-by-step reasoning in evaluation
- **Ternary scale**: Use SUCCESS/PARTIAL SUCCESS/FAILURE (binary scales amplify bias)
- **Task context**: Include environment details, action descriptions, screenshots

## Main Claims

1. **Agreement bias is pervasive**: Standard MLLM verifiers systematically over-validate agent behavior across 28+ scoring templates, 13+ model families, with TNR as low as 50%
2. **SGV mitigates agreement bias**: SGV improves TNR by up to 25pp, accuracy by up to 14pp, with more human-aligned evaluations
3. **Downstream benefits**: SGV-enabled verifiers improve task completion in self-improvement (+10pp) and online supervision (+9pp for ReAct on VWA)
4. **SGV is robust**: Works across model families, scales, and reasoning/thinking modes
