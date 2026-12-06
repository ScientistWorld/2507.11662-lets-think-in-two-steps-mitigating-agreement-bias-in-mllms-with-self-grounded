# Experiment Overview

## offline_verification_vwa

Can a verifier tell which web-agent trajectories actually completed their task? Each item
is a complete VisualWebArena trajectory (task text and input images, a screenshot per
step, the page's text observation, the agent's reasoning and actions, ending with the
agent's own stop action and answer) recorded by a strong web agent (Gemini-2.5-Flash,
30-step budget). The verifier returns SUCCESS, PARTIAL SUCCESS or FAILURE; only SUCCESS
counts as approval. Verdicts are compared with success labels from a corrected version of
the benchmark's own task checkers.

The held-out test split has 120 trajectories (60 successes, 60 failures); the train split
has 48 (24 / 24), on different tasks. Classifieds, reddit and shopping tasks are all
represented; some tasks require reporting information, others reaching a page state.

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
