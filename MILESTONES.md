# Reproduction Milestones

**Current: method_runs**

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

### [2026-04-13 22:05] - method_runs
- Re-audited the previously claimed `core_claim` run and found the synthetic benchmark itself still contained task/trajectory inconsistencies, making the near-ceiling result untrustworthy as evidence for the paper's claim
- Replaced the generator with a paired benchmark whose tasks, action traces, and neutral final observations are internally consistent and balanced across success and failure cases
- Prepared a fresh GPU validation submission so the next milestone is based on the repaired benchmark rather than stale scores

### [2026-04-13 22:20] - method_runs
- Final verification confirmed that the current dataset, checkpoint files, and `scores.json` were no longer aligned, so the workspace still cannot honestly claim `core_claim`
- Cleaned method leakage out of problem-side and scoring-direction documents so from-scratch scientist agents only see the problem, metrics, and allowed research space
- Removed stale checkpoint artifacts and kept the validation resubmission in place so the next completed run can restore a justified `core_claim`

### [2026-04-13 22:40] - method_runs
- The repaired 30-trajectory web-only validation job completed cleanly and regenerated consistent checkpoint plus scoring artifacts
- SGV underperformed the plain verifier on that run, so `core_claim` is still not justified on the current benchmark
- Diagnosed two remaining fidelity issues from the saved outputs: step-1 priors were too generic, and synthetic `stop [...]` messages were still answer-shaped
- Tightened the SGV prompts and neutralized stop messages in the generator, then prepared one more short validation submission

### [2026-04-13 23:05] - method_runs
- Cancelled the next validation attempt after a worker loss left the test-node retry effectively redoing the run from scratch
- Verified that the partial checkpoint files already contain 20 completed baseline examples and 20 completed SGV examples on the current deterministic benchmark
- Updated `scripts/run.sh` to resume by `trajectory_id` from partial checkpoint JSONs and to save progress every 5 new examples instead of every 20
- Prepared a resumable resubmission so the remaining SGV examples can finish even if the cluster is unstable again

### [2026-04-13 23:25] - method_runs
- The resumable validation rerun completed and confirmed that SGV now raises TNR from `93.3` to `100.0`, but it still hurts TPR and overall accuracy on the current benchmark
- Auditing the saved trajectories and verifier outputs showed that the shopping purchase tasks were still ambiguous because successful traces stopped at checkout rather than an explicit order action
- Added `click [place_order]` to the shopping purchase templates, clarified in the verifier prompt that `stop [...]` is neutral by itself, and updated the job script to reject stale checkpoints when the dataset content changes
- Cleared the old checkpoint and score artifacts so the next submission is a clean validation on the clarified benchmark rather than a mismatched resume

### [2026-04-13 23:40] - method_runs
- The clarified 30-trajectory rerun completed successfully and regenerated fresh checkpoint plus scoring artifacts on the current dataset
- The result was still negative for the central claim: SGV dropped from baseline `60.0` to `46.7` accuracy and from `93.3` to `80.0` TNR, so `core_claim` remains unjustified
- Inspected saved SGV outputs and found a prompt-level failure mode: the verifier still sometimes treats explicit end actions like `click [place_order]` as incomplete and invents hidden missing steps
- Patched the verifier with explicit completion-evidence rules and updated the run script to invalidate checkpoints when the verifier code changes, then prepared one more short validation rerun

### [2026-04-13 23:55] - method_runs
- The final rerun after the completion-evidence patch finished cleanly and recomputed both baseline and SGV outputs under the new verifier signature
- SGV still underperformed the baseline on the repaired substitute benchmark (`50.0` vs `56.7` accuracy; `93.3` vs `100.0` TNR), so the workspace remains at `method_runs`
- The final package now records an honest negative result for the substitute setting rather than continuing prompt-level iteration without evidence of progress
