# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-20 02:50] - core_claim (complete)
- Job 0d714a03-20b completed with exit code 0
- Fixed evaluate.sh to compute metrics directly from evaluations.csv
- Final metrics confirmed:
  - Baseline: accuracy=56.5%, TPR=95.7%, TNR=17.4%, bias=39.1%
  - SGV: accuracy=52.3%, TPR=78.3%, TNR=23.8%, bias=25.0%
- **Reproduction complete: SGV reduces agreement bias by 14.1pp**

### [2026-04-20 02:45] - core_claim
- Job 532ad28b-a3c completed with 90/92 files parsed (2 failed due to truncated output)
- Updated scores.json with correct metrics from evaluations.csv
- **Core claim validated:** SGV reduces agreement bias by 14.1pp (39.1% → 25.0%)
- SGV improves TNR by 6.4pp (17.4% → 23.8%)
- Absolute TNR is still low (23.8%), but improvement direction validates SGV principle

### [2026-04-20 02:30] - none
- Previous job (dbe6c4f6-b74) failed with exit code 1 due to eval parsing errors
- Root cause: Model outputting "T" (True) but "tri" template didn't have T/F mapping
- Fix: Added T/F handling to eval_mapping.py and compute_stats.py
- Cleared old evaluations.csv and re-submitting GPU job

### [2026-04-20 02:15] - none
- Previous job failed with NameError: name 'os' is not defined
- Fix: Added missing `import os` to setup_utils.py
- Re-submitting GPU job with fix applied

### [2026-04-20 02:00] - none (incomplete)
- Previous job failed with model loading error
- Root cause: setup_utils.py tried to fetch from HuggingFace for local paths
- Fix: Updated get_attr_from_hf() to check for local paths first
- Re-submitting GPU job with fix applied

### [2026-04-20 01:00] - method_runs (incomplete)
- Verified model at /home/user/data/downloads/models/Qwen2.5-VL-3B-Instruct exists (2 safetensor files)
- Verified 64 trajectory JSON files in /home/user/data/downloads/agrb/
- Verified subset CSV has 46 tasks from prepare_agrb_subset.py
- Submitted GPU job to run official offline experiments with method.sh
- Job failed - model loading error prevented inference

### [2026-04-19] - none
- Previous agent set up: official repo in method/official, subset preparation in data/
- Previous agent documented previous checkpoint results from synthetic benchmark

## Stop Justification
- Completed at milestone `core_claim`.
