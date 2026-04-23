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

## Status
Design complete. Ready for runner iteration.

## Runtime Findings After First Real Run

- The submitted CPU scoring job completed successfully and produced `scoring/scores_train.json` plus `scoring/scores_test.json` from the packaged trace outputs with no evaluator crash.
- The previous split numbers were not trustworthy: malformed `EVALUATION` blocks in the raw traces were being misread because the old parser accepted any line starting with `T` or `F` as a verdict.
- After fixing that parser bug and excluding the auxiliary `k_2p_expert` prior-only directory from method enumeration, the train/test split now measures the intended two packaged verifier settings consistently on real compute.
- Aggregate train vs test remains informative rather than byte-identical:
  baseline `accuracy/tnr = 86.4/90.9` on train and `75.0/66.7` on test;
  SGV `68.2/63.6` on train and `70.8/58.3` on test.
- The held-out split is therefore usable as an anti-shortcut check, but the existing final checkpoint does not contain the `gemini_2.5_flash_sgv_same_family_3priors` result directory, so `prior_diversity_vwa` is only partially populated and is annotated in both score files.
- Supplementary domain diagnostics remain useful, though `shopping` is saturated for the baseline on train; this saturation does not affect the main aggregate contract because the domain files are diagnostic-only.
