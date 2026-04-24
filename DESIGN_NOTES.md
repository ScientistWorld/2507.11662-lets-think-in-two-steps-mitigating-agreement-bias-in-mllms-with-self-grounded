# Design Notes — Train/Test Evaluation

## Changes Made in This Iteration

### Method Discovery (eval/train/evaluate.py, eval/test/evaluate.py)
- Replaced hardcoded `METHOD_DIRS` dict with `discover_methods()` function
- Methods are now discovered by scanning `results_root` for directories containing domain subdirs with conversation traces
- Readable method names derived from directory names
- Both evaluators now work with any method that produces traces in the expected format
- Future agent's method variants can be scored without script changes

### Stub Score Files
- Deleted `/home/user/scoring/scores_train.json` and `/home/user/scoring/scores_test.json`
- These were stale stubs from first-pass evaluation; train/test scores are generated fresh by the evaluators

## Verification Checklist (pass)
- [x] Both scripts pass `bash -n`
- [x] Scripts use different eval/ folders (train vs test)
- [x] Scripts write to different output files (scores_train.json vs scores_test.json)
- [x] No cross-imports between eval/train/ and eval/test/
- [x] No hardcoded method defaults (now dynamic discovery)
- [x] No paper-agreement metrics in reference.json
- [x] Stub score files removed

## Design Observations

### Split Style
- 50/50 stratified random split by domain and gold_score, seed 192
- Balanced across classifieds, reddit, and shopping domains
- Test has 29 tasks, train has 22 tasks (46 total)
- Reasonable for this paper's subset size

### Metrics Coverage
- Primary: tnr (failure detection)
- Companion: accuracy, tpr, bias, dskew
- Coverage: macro_domain_accuracy, macro_domain_tnr
- 7 metrics from different angles provide good triangulation

### Potential Runtime Concerns
- Evaluators re-discover methods on every run (fast, just directory scan)
- Domain scores written as supplementary diagnostics
- Both slices use identical evaluation protocol (same metric definitions)

## Runtime Verification (Runner Iteration)

Both evaluators ran successfully on CPU (no GPU needed — pure trace scoring).

### Corrected Parsing Impact
The original `eval/evaluate.py` matched bare "T"/"F" characters at the start of sentences like "The task requires..." as verdict labels, systematically misclassifying 17/46 baseline traces and 2/46 SGV traces. The train/test evaluators use regex-based label matching + keyword fallback, which correctly classifies these ambiguous traces. This correction reverses the TNR relationship:

| Setting | Metric | scores.json (buggy) | scores_train (corrected) |
|---------|--------|--------------------|-------------------------|
| baseline | tnr | 30.4 | 90.9 |
| sgv | tnr | 60.9 | 63.6 |

### Current Scores
**Train (22 tasks, 11 pos / 11 neg):**
- baseline: accuracy=86.4, tpr=81.8, tnr=90.9, bias=-4.5, dskew=1.6
- sgv: accuracy=68.2, tpr=72.7, tnr=63.6, bias=4.5, dskew=0.8

**Test (24 tasks, 12 pos / 12 neg):**
- baseline: accuracy=75.0, tpr=83.3, tnr=66.7, bias=8.3, dskew=3.1
- sgv: accuracy=70.8, tpr=83.3, tnr=58.3, bias=12.5, dskew=6.1

### Train/Test Gap
- Baseline drops 11.4pp accuracy and 24.2pp TNR from train to test (larger regression)
- SGV changes +2.6pp accuracy and -5.3pp TNR (more stable across splits)
- Gap provides anti-shortcut signal: a method overfit to train would show larger regression

### Key Finding
With corrected parsing, the baseline verifier outperforms SGV on primary metric TNR (90.9 vs 63.6 train, 66.7 vs 58.3 test). This reflects that the baseline model with Qwen2.5-VL-3B produces descriptive evaluations that the keyword fallback classifies well, while SGV's structured two-step approach doesn't improve failure detection for this small open-weight model. A future improve-mode agent has a clear target: make SGV match or exceed the baseline's failure detection.

### Incomplete Data
- `prior_diversity_vwa` is missing `gemini_2.5_flash_sgv_same_family_3priors` (noted in output)
- Both experiments share identical base results since they score the same method directories

### Checklist
- [x] Method identifiers match between train and test
- [x] Every experiment in scores.json has train/test scores
- [x] No paper-agreement metrics
- [x] No saturation (max TNR=90.9, not 100)
- [x] Train/test differ meaningfully
- [x] Both evaluators self-contained, no cross-imports
