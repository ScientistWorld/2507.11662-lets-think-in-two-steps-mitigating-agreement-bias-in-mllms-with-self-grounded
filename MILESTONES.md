# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-04-24 01:13] - core_claim_plus
- Confirmed the packaged official-subset SGV run remains the current highest validated result.
- Rewired `scripts/run.sh` to execute the official reproduction pipeline, split evaluators, and validation instead of a stale scoring-only path.
- Prepared the next GPU submission to generate the same-family three-prior SGV ablation needed for `secondary_claims`.

### [2026-04-24 01:27] - core_claim_plus
- Audited the continuation workspace and confirmed the packaged SGV implementation and evaluator remain real, independent, and consistent with the paper's two-step method.
- Verified that the latest completed cluster job was an older CPU scoring-only run that predates the repaired `scripts/run.sh`, so the intended multiprior ablation still has not been executed.
- Added a submission-time guard so any future `RUN_MULTIPRIOR=1` job fails unless the requested multiprior result directory and `prior_diversity_vwa` score entry are both present.

## Stop Justification
- Not stopped. The next productive step is a resumable multiprior ablation run.
