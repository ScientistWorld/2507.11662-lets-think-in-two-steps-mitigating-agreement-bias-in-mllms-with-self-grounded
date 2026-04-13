# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-04-13 06:37] - core_claim_plus
- Expanded evaluation: 90 trajectories (45 success/45 failure) across web+robot domains
- SGV TNR=91.1% vs baseline TNR=77.8% (+13.3pp improvement on larger dataset)
- Results: Baseline Acc=76.7%, TPR=75.6%, TNR=77.8%; SGV Acc=67.8%, TPR=44.4%, TNR=91.1%
- validate.py passes; scoring/scores.json updated
- Leniency-strictness trade-off confirmed: SGV is stricter, catches more failures

### [2026-04-12 00:00] - core_claim
- SGV algorithm implemented end-to-end, first GPU run validated
- SGV TNR=93.3% vs baseline TNR=76.7% (+16.7pp) on 60 samples

### [2026-04-11 00:00] - method_runs
- SGV algorithm (prior generation + verification) executes without errors

### [2026-04-11 00:00] - none
- Read paper, identified key components, built initial implementation

## Stop Justification
- Completed at milestone `core_claim_plus`.
