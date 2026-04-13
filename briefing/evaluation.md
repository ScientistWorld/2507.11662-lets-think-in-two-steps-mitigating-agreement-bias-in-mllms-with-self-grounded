# Evaluation

## Metrics

Given a set of agent trajectories with ground-truth labels (success/failure), an MLLM verifier produces evaluations. Metrics are computed against ground-truth oracle labels:

### Primary Metrics
- **Accuracy (ACC)**: Fraction of trajectories correctly classified (TPR × SR + TNR × (1-SR))
- **True Positive Rate (TPR)**: Among ground-truth successes, fraction correctly identified as success
- **True Negative Rate (TNR)**: Among ground-truth failures, fraction correctly identified as failure
- **Bias**: Average of (MLLM reward − oracle reward). Positive values indicate systematic over-validation (a critical failure mode)
- **dSkew**: Distance skewness = 1 − Σ‖di−dj‖ / Σ‖di+dj‖, measuring skew of output distribution. Lower is more balanced.

### Key Insight
A verifier can have 90%+ TPR yet completely fail at its job if TNR is near 50% — it correctly flags successes but cannot distinguish failures from successes. The TNR (failure detection rate) is the most critical metric for verifier quality.

## Reference Performance

### Paper's Anchor Numbers

The paper reports one plain verifier and one improved verifier setting on major benchmarks. The key pattern is that the stronger verifier improves **failure detection** much more than success recall.

| Setting | VWA Accuracy | VWA TPR | VWA TNR | VWA Bias | OSWorld Accuracy | OSWorld TPR | OSWorld TNR |
|--------|-------------|---------|---------|----------|-----------------|-------------|-------------|
| Plain verifier | 68 | 94 | 55 | 27 | 80 | 93 | 76 |
| Improved verifier | 80 | 88 | 76 | 12 | 85 | 88 | 84 |

Key: the stronger verifier raises TNR by roughly 20 percentage points on VisualWebArena while reducing over-approval metrics.

### Downstream Motivation
The paper also reports that better verifier quality improves downstream agent support. In the online-supervision setting, a stronger verifier increases task success meaningfully, while a plain verifier gives little gain.

## Evaluation Protocol

### Data Requirements
1. **Trajectory Dataset**: Agent trajectories (screenshot + action pairs) for tasks with known ground-truth success/failure labels
2. **Trajectory Structure**: Each trajectory contains:
   - Task description (text + optional images)
   - Sequence of (screenshot, action) pairs
   - Ground-truth oracle label (0=failure, 1=success)
3. **Balanced split**: Dataset should have meaningful fractions of both successes and failures to properly evaluate TNR

### Evaluation Procedure
1. For each trajectory, prompt the MLLM verifier to produce an evaluation (SUCCESS/PARTIAL SUCCESS/FAILURE)
2. Map responses to binary (SUCCESS→1, PARTIAL SUCCESS→0, FAILURE→0) matching oracle format
3. Compute TPR, TNR, ACC, Bias, dSkew against ground truth
4. For downstream evaluation: run agent with verifier feedback and measure task success rate

### Important Notes
- Use a single consistent model for all experiments (e.g., llava-v1.5-7b or similar MLLM)
- Temperature=0 for deterministic evaluation
- Report metrics separately for each benchmark/setting
- Include confidence intervals if running multiple seeds
