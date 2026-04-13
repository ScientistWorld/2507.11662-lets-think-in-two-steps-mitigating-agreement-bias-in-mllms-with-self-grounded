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
