# Evaluation Targets

## offline_verification_vwa
Offline verification of the paper's own VisualWebArena trajectories (Gemini-2.5-Flash
ReAct agent, 30-step budget; trajectories that hit the budget excluded) against the
paper's labels for them (its corrected VWA oracle). Hidden test: 120 trajectories
(60 successes / 60 failures) on tasks disjoint from the 48-trajectory train split. Every number is recomputed by `eval/test/evaluate.py` from the
verdicts the verifier writes while the hidden test runs it.

- Primary metric: `balanced_accuracy` (higher is better).
- Benefit metrics: `tnr` (failure detection, the paper's emphasis), `accuracy`.
- Constraint metrics: `tpr` (failure detection must not be bought by rejecting successes),
  `abs_bias` and `dskew` (approval rate and error balance; lower is better).
- Baselines in `scoring/scores_test.json`: `step_count_rule` (model-free: approve iff the
  trajectory has at most 4 steps, threshold chosen on train) and `no_sgv` (the paper's
  baseline verifier prompt, same backbone). Reference: `sgv`.
- Paper anchors (paper Tab. 1, all of the paper's VWA trajectories): Gemini-2.5-Flash
  accuracy 68 → 80, TPR 94 → 88, TNR 55 → 76, bias 27 → 12, dSkew 24 → 8; Qwen3-32B
  69 → 76, 92 → 88, 57 → 71, 25 → 14, 21 → 11 (kept in `scoring/reference.json` under
  `_paper_*`; the gym uses a 120-trajectory test subset and Qwen2.5-VL-32B, so these are
  context, not targets).

To improve on this environment a verifier must raise balanced accuracy (catch more failures
without rejecting more successes) and keep its approval rate close to the true success rate.
