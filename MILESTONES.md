# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-04-24 01:13] - core_claim_plus
- Confirmed the packaged official-subset SGV run remains the current highest validated result.
- Rewired `scripts/run.sh` to execute the official reproduction pipeline, split evaluators, and validation instead of a stale scoring-only path.
- Prepared the next GPU submission to generate the same-family three-prior SGV ablation needed for `secondary_claims`.

## Stop Justification
- Not stopped. The next productive step is a resumable multiprior ablation run.
