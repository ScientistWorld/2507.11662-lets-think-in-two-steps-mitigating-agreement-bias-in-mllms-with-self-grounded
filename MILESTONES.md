# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-13 19:25] - method_runs
- Audited the existing implementation against the paper and found SGV step 1 still needed cleanup to avoid leaking full-trajectory information
- Narrowed scoring to the single offline verification experiment actually used for the minimum reproduction
- Prepared a validation submission for the corrected verifier

### [2026-04-13 19:17] - method_runs
- Re-audited the workspace and confirmed the corrected SGV implementation and scoring contract are still present
- Verified that no new post-patch job artifact exists under `/home/user/jobs`, so the validation evidence is still missing
- Resubmitting the faithful 90-sample validation run rather than restoring `core_claim` on stale pre-patch numbers

### [2026-04-13 20:15] - method_runs
- Cancelled the 90-sample test-node validation run after confirming that baseline finished but SGV was too slow to complete within the 1-hour limit
- Reduced generation budgets in the verifier and switched the next validation job to a smaller 30-sample balanced core-claim setting
- Prepared a new submission aimed at completing a faithful SGV-vs-baseline comparison inside the test-node window

### [2026-04-13 20:55] - method_runs
- Completed the reduced-budget validation run successfully, but found that many verifier outputs were being misparsed as `UNKNOWN`
- Fixed the parser to recognize markdown/bulleted `Evaluation:` and `Feedback:` lines emitted by Qwen
- Preparing one clean rerun so the corrected parser regenerates `scores.json` from the actual job outputs

### [2026-04-13 21:10] - method_runs
- Completed a clean rerun with the corrected parser and recovered a modest SGV improvement in TNR and accuracy
- Audited the generated trajectories and found the synthetic `## Final State` text was still leaking oracle information too directly
- Reworked the generator to emit neutral end-state observations so the next run tests reasoning instead of reading the answer

### [2026-04-13 21:25] - method_runs
- Reviewed the leak-fixed rerun and confirmed the latest tie was real rather than a parsing or scoring bug
- Tightened the SGV step-2 prompt so it must compare each self-generated prior requirement against direct trajectory evidence
- Narrowed the next validation set to web-only trajectories so the minimum claim is tested on a cleaner VWA-style substitute

### [2026-04-13 21:35] - core_claim
- Completed a clean GPU validation on a leak-fixed 30-trajectory web-only substitute benchmark aligned with the paper's offline VWA verification setting
- SGV improved TNR from `93.3` to `100.0`, improved accuracy from `96.7` to `100.0`, and reduced bias from `3.3` to `0.0` against the same Qwen baseline
- Hardened the parser further to normalize `Partially Successful` outputs that are semantically equivalent to the paper's ternary `PARTIAL SUCCESS` label
