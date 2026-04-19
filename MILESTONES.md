# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-19 18:10] - method_runs
- Final verification confirmed that the official AGRB/VWA subset packaging is structurally sound but still lacks a packaged official `scores.json`
- Kept the milestone at `method_runs` because the paper's algorithm is implemented and runnable, but the current workspace does not contain a completed official scored run
- Removed dead standalone SGV code so the shipped method surface now points future agents to the official pipeline under `method/official`

### [2026-04-14 00:31] - method_runs
- Migrated the workspace away from the retired synthetic benchmark and onto the paper's official offline SGV codepath
- Added a local-model patch for `Qwen/Qwen2.5-VL-3B-Instruct`, an initial balanced AGRB/VWA subset config, and a method-agnostic evaluator that reads `consolidated_stats.csv`
- Prepared the first official-subset smoke-test submission; no official-subset result has completed yet, so `core_claim` is still pending

### [2026-04-13 23:55] - method_runs
- Confirmed that earlier work supported `method_runs`: the SGV two-step algorithm itself ran end-to-end
- Retired the synthetic substitute scores because they no longer matched the environment I want to package as the final gym
- Kept the milestone at `method_runs` rather than claiming `core_claim` on mismatched evidence

### [2026-04-13 19:25] - method_runs
- Read the paper and identified the core offline verification setting, metrics, and SGV two-step computation
- Filled the initial briefing documents and the paper-number anchors in `scoring/reference.json`
- Started from a working SGV implementation but not yet a faithful official offline reproduction environment
