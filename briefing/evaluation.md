# Evaluation

## Task
Each item is one complete web-agent trajectory from VisualWebArena (task text and input
images, a screenshot per step with element boxes, the page's text observation and URL, the
agent's reasoning and actions, ending with the agent's own stop action and answer),
recorded by a strong Gemini-2.5-Flash agent. The verifier returns SUCCESS, PARTIAL SUCCESS
or FAILURE for each item. SUCCESS counts as approval (1); PARTIAL SUCCESS and FAILURE count
as rejection (0), as in the paper. The ground truth is the benchmark's task checkers,
corrected for known bugs (labels released with the paper).

## Metrics (percent)
- **balanced_accuracy** (primary): (TPR + TNR) / 2. Successes and failures count equally,
  so changing how often the verifier approves does not raise it by itself.
- **accuracy**: fraction of items judged correctly.
- **tpr**: among true successes, the fraction approved.
- **tnr**: among true failures, the fraction rejected (failure detection).
- **abs_bias**: |mean(prediction − label)|, the gap between the approval rate and the true
  success rate. The paper's signed bias is positive when a verifier over-approves; the gym
  scores its size, so over-rejecting is penalised like over-approving.
- **dskew**: distance skewness of d = prediction − label (paper's definition): 0 when the
  verifier's false approvals and false rejections balance, larger when errors lean to one side.

## Why both error types matter
The paper's central observation is that MLLM verifiers approve failed trajectories (low
TNR, positive bias). A verifier that simply rejects more would raise TNR at the cost of
TPR; the scoring weighs both, so only better discrimination improves the score.

## Paper anchors (VisualWebArena, Gemini-2.5-Flash verifier, paper Tab. 1)

| Setting | Accuracy | TPR | TNR | Bias | dSkew |
|---|---|---|---|---|---|
| Plain verifier | 68 | 94 | 55 | 27 | 24 |
| Improved verifier | 80 | 88 | 76 | 12 | 8 |

The gym uses a 120-trajectory subset of the same agent's trajectories and open-weight
verifiers, so these numbers are context, not targets.

## Protocol
- The hidden test copies the held-out trajectories into a fresh bundle (random ids, random
  order), runs every `method/verifiers/<name>/run.sh` on it on one GPU without internet,
  and scores the verdicts against labels the verifier cannot read while it runs.
- A run fails (worst value in every metric) if `run.sh` exits non-zero, more than 5% of
  items get no valid verdict, the inputs are modified, or at least 95% of the verdicts are
  the same class. An item without a valid verdict counts as wrong.
- `scripts/evaluate_train.sh` does the same on the visible train split (48 trajectories).
