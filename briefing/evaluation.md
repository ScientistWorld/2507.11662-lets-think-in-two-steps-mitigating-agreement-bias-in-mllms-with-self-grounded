# Evaluation

## Metrics

Given a set of agent trajectories with ground-truth success or failure labels, a verifier produces judgments that are scored against the oracle labels.

- **Accuracy (ACC)**: overall fraction of correctly judged trajectories
- **True Positive Rate (TPR)**: among true successes, the fraction judged as success
- **True Negative Rate (TNR)**: among true failures, the fraction judged as failure
- **Bias**: average signed tendency to over-approve or over-reject relative to the oracle. Positive values indicate over-validation.
- **dSkew**: output-distribution skewness. Lower values indicate a more balanced verifier.

## Why TNR Matters

A verifier can look strong on success cases while still failing at the scientific goal if it approves too many bad trajectories. For this problem, failure detection is the key difficulty, so TNR is the primary metric.

## Paper Anchors

The paper reports that a stronger verification setting improves failure detection much more than success recall on major benchmarks.

| Setting | VWA Accuracy | VWA TPR | VWA TNR | VWA Bias | OSWorld Accuracy | OSWorld TPR | OSWorld TNR |
|--------|-------------|---------|---------|----------|------------------|-------------|-------------|
| Plain verifier | 68 | 94 | 55 | 27 | 80 | 93 | 76 |
| Improved verifier | 80 | 88 | 76 | 12 | 85 | 88 | 84 |

These numbers are included as anchors for what the benchmark is intended to measure, not as requirements for a future scientist's method.

## Evaluation Protocol

### Data Requirements
1. A trajectory dataset with task descriptions, observations, actions, and oracle success or failure labels.
2. A meaningful mix of successful and failed trajectories so both TPR and TNR are measurable.
3. A consistent inference protocol across all compared settings.

### Procedure
1. Run the verifier on each trajectory and collect a categorical judgment.
2. Map the judgment to the binary success or failure format used by the oracle labels.
3. Compute `accuracy`, `tpr`, `tnr`, `bias`, and `dskew`.
4. Report metrics per benchmark or comparison setting rather than pooling unrelated settings together.

### Reporting Rules
- Keep the verifier backbone fixed within a scored comparison.
- Use deterministic decoding for the scored setting unless a benchmark explicitly defines otherwise.
- Keep preprocessing and prompt formatting consistent across compared methods.
- If multiple seeds are used, report aggregate statistics rather than only the best run.
