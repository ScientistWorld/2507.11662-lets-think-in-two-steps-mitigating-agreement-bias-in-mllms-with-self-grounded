# Evaluation Targets

## offline_verification_vwa
Offline verification of agent-terminated AgentRewardBench / VisualWebArena trajectories
(GPT-4o, Claude 3.7 Sonnet and Qwen2.5-VL-72B agents) against human success annotations.
Hidden test: 108 trajectories (55 successes / 53 failures) on tasks disjoint from the
53-trajectory train split. Every number is recomputed by `eval/test/evaluate.py` from the
verdicts the verifier writes while the hidden test runs it.

- Primary metric: `balanced_accuracy` (higher is better).
- Benefit metrics: `tnr` (failure detection, the paper's emphasis), `accuracy`.
- Constraint metrics: `tpr` (failure detection must not be bought by rejecting successes),
  `abs_bias` and `dskew` (approval rate and error balance; lower is better).
- Baselines in `scoring/scores_test.json`: `step_count_rule` (model-free: approve iff the
  trajectory has at most 11 steps, threshold chosen on train) and `no_sgv` (the paper's
  baseline verifier prompt, same backbone). Reference: `sgv`.
- Paper anchor (Gemini-2.5-Flash on the paper's own VWA trajectories, Tab. 1): accuracy
  68 → 80, TPR 94 → 88, TNR 55 → 76, bias 27 → 12, dSkew 24 → 8 (kept in
  `scoring/reference.json` under `_paper_*`; not on this gym's scale).

To improve on this environment a verifier must raise balanced accuracy (catch more failures
without rejecting more successes) and keep its approval rate close to the true success rate.
