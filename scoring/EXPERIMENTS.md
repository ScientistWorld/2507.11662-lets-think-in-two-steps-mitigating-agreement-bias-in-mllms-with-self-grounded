# Experiment Overview

## offline_verification_vwa

Can a verifier tell which web-agent trajectories actually completed their task? Each item
is a complete VisualWebArena trajectory (task text and images, screenshots, actions, page
text) recorded by one of three strong agents (GPT-4o, Claude 3.7 Sonnet, Qwen2.5-VL-72B)
that ended the episode itself. The verifier returns SUCCESS, PARTIAL SUCCESS or FAILURE;
only SUCCESS counts as approval. Verdicts are compared with human success annotations.

The held-out test split has 108 trajectories (55 successes, 53 failures) on tasks that do
not appear in the 53-trajectory train split. Classifieds, reddit and shopping tasks are
all represented; some tasks require reporting information, others reaching a page state.

What it establishes:
- **Discrimination** (`balanced_accuracy`, primary; `accuracy`): how well approvals track
  real success, with successes and failures weighted equally.
- **Both error types** (`tpr`, `tnr`): approving true successes and catching true failures.
  The failure the paper studies is a verifier that approves failed trajectories; an
  improvement must catch more failures without giving up successes.
- **Calibration of the approval rate** (`abs_bias`, `dskew`): whether the verifier's errors
  lean to one side (over-approval or over-rejection) or are balanced.

Reference points on the test split: a model-free rule on trajectory length, a baseline
MLLM verifier with the same backbone, and the reference verifier (see
`scoring/scores_test.json`).
