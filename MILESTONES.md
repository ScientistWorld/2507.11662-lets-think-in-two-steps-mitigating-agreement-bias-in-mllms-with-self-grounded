# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-19 23:40] - none
- Read the paper and identified the core SGV two-step verifier setup, main offline VWA metrics, and the official repository structure.
- Filled in the method-agnostic briefing and scoring reference files for the offline verification claim.

### [2026-04-20 00:55] - method_runs
- Packaged the official repository under `method/official`, added the AGRB/VWA subset preparation script, and wired the reproduction scripts around the official offline config.
- Verified the SGV method logic on the earlier synthetic benchmark artifacts while keeping the official subset run as the pending milestone gate.

### [2026-04-20 02:29] - method_runs
- Patched the official `_batch_generate_from_provider` batching bug that crashed the Hugging Face subset run with an `UnboundLocalError`.
- Replaced the ad hoc scorer with an evaluator that calls the paper's own `compute_all_stats` code and now fails loudly if any task is missing an evaluation label.
- Prepared the next submission to rerun the AGRB/VWA subset from a clean result directory so the next `scores.json` is tied to a fresh official execution.
