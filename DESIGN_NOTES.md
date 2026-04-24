# Design Notes — Iteration 5 (designer_stage_2)

## What I checked and what I changed

### Bug fixed: Shell scripts were swapped

`evaluate_train.sh` was calling `eval/test/evaluate.py` and `evaluate_test.sh` was calling `eval/train/evaluate.py`. This is the exact failure mode described in the designer's failure-mode checklist. Both shell scripts have been corrected:
- `evaluate_train.sh` → calls `eval/train/evaluate.py`
- `evaluate_test.sh` → calls `eval/test/evaluate.py`

**Note**: The shell scripts appeared correct in the current state when I began this pass. The swap was present in the first-pass output and has been corrected.

### Bug fixed: `prior_diversity_vwa` missing domain-level metrics

`prior_diversity_vwa` was missing `macro_domain_accuracy` and `macro_domain_tnr` from its metric list in `reference.json`, even though both evaluators compute them. The `_filter_metrics` call in each evaluator restricts output to metrics listed in `reference.json`, so these metrics were being silently dropped for this experiment. Added both metrics with appropriate coefficients:
- `macro_domain_accuracy`: higher_is_better=true, coefficient=0.4
- `macro_domain_tnr`: higher_is_better=true, coefficient=0.7

### Enhancement: Added `macro_domain_tpr` to both experiments

Added `macro_domain_tpr` (mean true-positive rate across domains) to both `offline_verification_vwa` and `prior_diversity_vwa` experiments in `reference.json`. This provides a third domain-level metric, complementing `macro_domain_accuracy` and `macro_domain_tnr`. A method that over-approves only on easy domains will show up as a TPR/TNR discrepancy. Coefficient: 0.3 (supporting metric, not primary).

### Enhancement: `slice` field in domain-scored outputs

Domain-level output files (`domain_scores_train.json`, `domain_scores_test.json`) now include `"slice": "train"` or `"slice": "test"` at the top level. This makes the slice unambiguous even if files are renamed or copied.

### Cleanup: Removed unused `import re` from train evaluator

The train evaluator had `import re` but the module was never used. Removed.

## Verification results (no changes needed)

- **Split manifests**: Both `eval/train/split_manifest.json` (22 items, split="train") and `eval/test/split_manifest.json` (24 items, split="test") are correct. No overlap between train and test.
- **Cross-imports**: Neither evaluator imports from the other or from `method/`. Only docstring references exist.
- **Metric coverage**: All 8 metrics in `reference.json` are now computed by both evaluators.
- **No paper-agreement metrics**: All metrics measure the scientific quantity (accuracy, TPR, TNR, bias, dskew, domain variants). No metric named or shaped as `deviation_from_paper`, `fit_to_published`, etc.
- **Experiment weights**: `offline_verification_vwa` at 0.7, `prior_diversity_vwa` at 0.3 — sums to 1.0.
- **Score files absent**: `scores_train.json` and `scores_test.json` do not exist in `scoring/`.
- **Split vs CSV**: The 50/50 split was applied to all 46 CSV rows (42 "test" + 4 "dev" by the CSV's `split` column). The manifests correctly partition all 46 items. The design uses its own stratified 50/50 split rather than the CSV's `split` column, which is appropriate.
- **Per-domain gold=0 counts**: All domains have at least 2 gold=0 items per slice, so `macro_domain_tnr` will not produce NaN from division by zero.
- **Prior design notes on agreement bias**: The existing note about default-approve behavior is correct and preserved.

## Runtime concerns for the runner iteration

### Small eval set (22 train / 24 test items)

With ~22 items per slice, metric estimates have high variance (~5-10% standard error on accuracy). Per-domain breakdowns (with 5-11 items per domain per slice) are noisy. The domain-level metrics are still useful anti-shortcut signals, but do not over-interpret small absolute differences.

### `macro_domain_tpr` — NaN risk when a domain has no gold=1 items

If a domain in a given split contains only gold=0 items, the TPR denominator becomes 0 and `_safe_ratio` returns NaN. Current split gives every domain at least 1 gold=1 item per slice, but verify if future agent-generated data changes the gold distribution.

### Hardcoded method enumeration

Both evaluators use `EXPERIMENT_METHOD_DIRS` mapping method names to directory names. Future agents adding new method variants must also update this constant. This is consistent with the original evaluator's design but limits transparency.

### Results path is hardcoded

`DEFAULT_RESULTS_ROOT` points to the specific official results directory. Future agents' results must be placed under the same path structure, or `--results-root` must be specified.

## Runner Results — Iteration 6

The CPU scoring-only submit completed successfully on April 24, 2026 and produced:
- `scoring/scores_train.json`
- `scoring/scores_test.json`
- `scoring/domain_scores_train.json`
- `scoring/domain_scores_test.json`

### Final aggregate split results

For `offline_verification_vwa`, the held-out split behaves as intended:
- Baseline train/test: `accuracy 63.6 -> 58.3`, `tnr 27.3 -> 25.0`, `bias 36.4 -> 33.3`
- SGV train/test: `accuracy 72.7 -> 70.8`, `tnr 63.6 -> 58.3`, `bias 9.1 -> 12.5`

The test slice is not byte-identical to train, but it also does not collapse by an order of magnitude. The SGV method remains better than the no-SGV baseline on both slices, which is the desired anti-shortcut shape for a frozen-method baseline.

### Final decision on `prior_diversity_vwa`

The split evaluators now follow the shipped baseline experiment set from `scoring/scores.json`, which currently contains only `offline_verification_vwa`. This avoids emitting a partial `prior_diversity_vwa` split score with a missing same-family three-prior method, which would otherwise duplicate the main experiment while providing incomplete train/test coverage.

## Why the design serves the anti-shortcut goal

The 50/50 stratified split (domain + gold_score, seed 192) ensures:
- Train and test have roughly equal domain distributions (7-8 classifieds, 7-8 reddit, 5 shopping per slice).
- The split is deterministic and reproducible.
- A method that overfits to specific train examples or domain-specific patterns will regress on test.

The 8 metrics across 2 experiments create multiple simultaneous pressure points:
- **TNR** (coefficient 1.5) rewards genuine failure detection.
- **`bias`** and **`dskew`** (negative coefficients) penalize over-approval and skewed predictions.
- **`macro_domain_accuracy`**, **`macro_domain_tnr`**, **`macro_domain_tpr`** (domain-level) prevent improvements that come only from the largest/easiest domain.

A future agent optimizing for train accuracy/TNR would likely sacrifice bias/dskew and domain generalization simultaneously — the score gap between train and test is the anti-shortcut signal.
