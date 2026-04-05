# Problem Definition

## Research Question
How can we reliably use Multimodal Large Language Models (MLLMs) as verifiers to judge whether AI agents have successfully completed tasks in open-ended environments (web navigation, computer use, robotics)? Specifically, when agents produce trajectories of actions and observations, can we get MLLMs to accurately identify both when agents succeed AND when they fail?

## Why It Matters
MLLMs are increasingly used as verifiers for agent behavior in applications like:
- Self-improvement pipelines (Reflexion): verifier provides feedback to help agents learn from failures
- Online supervision: verifier monitors agents during execution and steers them toward success
- Trajectory filtering: verifier selects good trajectories for fine-tuning
- Agent benchmarking: verifier scores agent performance

If MLLM verifiers systematically over-validate agent behavior (judging flawed trajectories as successful), these applications fail precisely when they're most needed — when agents make mistakes. This undermines agent reliability in real-world tasks.

## Success Criteria
A good MLLM verifier must:
1. **Identify successes correctly**: High true positive rate (TPR) — correctly flag successful trajectories as successful
2. **Identify failures correctly**: High true negative rate (TNR) — correctly flag failed trajectories as failed
3. **Have balanced output distribution**: Not systematically over-validate agent behavior
4. **Improve downstream applications**: When used as feedback, verifier corrections should actually improve agent task completion rates

The central challenge is **failure detection**: the TNR metric is what distinguishes a useful verifier from a rubber-stamping one.
