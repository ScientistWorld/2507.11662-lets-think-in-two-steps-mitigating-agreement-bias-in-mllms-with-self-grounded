# Evaluation Targets

## Primary: offline_verification_vwa
**Offline verification on VisualWebArena — main benchmark from the paper.**
- **Metric**: TNR (true negative rate) — higher is better. This measures failure detection.
- **Context**: Paper shows SGV improves TNR from ~55% to ~76% (+21pp) on Gemini-2.5-Flash.
- **How to run**: Load synthetic trajectories, run verifier, compute metrics.

## Primary: offline_verification_osworld
**Offline verification on OSWorld — computer use benchmark.**
- **Metric**: TNR (true negative rate) — higher is better.
- **Context**: Paper shows SGV improves TNR from ~63% to ~81% (+18pp).
- **How to run**: Same as VWA but with OSWorld-format synthetic trajectories.

## Constraint: agreement_bias_detection
**Verifier must NOT exhibit strong agreement bias.**
- **Metric**: Bias (lower is better). Positive bias = systematic over-validation.
- **Context**: Baseline verifiers show Bias ~27% (strongly over-validate). SGV reduces to ~12%.
- **How to run**: Compute Bias = mean(MLLM_reward - oracle_reward).

## Ablation: vs_no_sgv
**SGV must outperform the baseline (no prior generation).**
- **Metric**: TNR gap (SGV_TNR - baseline_TNR). Higher is better.
- **Context**: Paper shows +20pp improvement in failure detection.
- **How to run**: Run both methods on same trajectories, compare TNR.

## Downstream: online_supervision_vwa
**Task completion with verifier-guided agent (advanced).**
- **Metric**: Success rate (%) — higher is better.
- **Context**: Paper shows SGV boosts ReAct agent from 45% to 54% (+9pp).
- **How to run**: Run agent with verifier feedback, measure task completion.
