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

## Baselines and Targets

### Paper's Reported Numbers (Gemini-2.5-Flash as verifier)

| Method | VWA Accuracy | VWA TPR | VWA TNR | VWA Bias | OSWorld Accuracy | OSWorld TPR | OSWorld TNR |
|--------|-------------|---------|---------|----------|-----------------|-------------|-------------|
| No SGV (baseline) | 68 | 94 | 55 | 27 | 80 | 93 | 76 |
| SGV | 80 | 88 | 76 | 12 | 85 | 88 | 84 |

Key: SGV improves TNR by ~20pp (failure detection) while only slightly reducing TPR, dramatically reducing Bias and dSkew.

### Downstream Impact
When SGV verifiers are used for online supervision of a ReAct agent on VisualWebArena:
- Base agent: 45% success rate
- + No-SGV verifier: 46% (negligible improvement)
- + SGV verifier: 54% (+9pp, 20% relative improvement)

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
