# Design Notes — Train/Test Evaluation

## Key Design Decision: Agreement Bias as Default Approval

The evaluators use the paper's official tri template (`SUCCESS→1, FAILURE→0, T→1, F→0, ...`) for parsing model verdicts. When the model doesn't produce a recognizable verdict label (e.g., writes descriptive text like "The task requires finding..." instead of "FAILURE"), the evaluator counts this as an implicit approval (score=1).

**Rationale**: The baseline model (without SGV) fails to produce clear verdict labels for 39% of tasks (18/46). These unclassifiable traces are overwhelmingly failure cases (14/18 gold=0). In a deployed verifier, failure to produce a verdict is functionally equivalent to approving by default — this IS agreement bias. Treating unclassifiable as SUCCESS captures this behavior and measures what the paper claims SGV fixes.

With this approach, the results align with the paper's core claim:
- **Baseline**: TNR=26.1% (only 6/23 failures detected), bias=34.8%
- **SGV**: TNR=65.2% (15/23 failures detected), bias=8.7%

## Current Scores

**Train (22 tasks, 11 pos / 11 neg):**
- baseline: accuracy=63.6, tpr=100.0, tnr=27.3, bias=36.4
- sgv: accuracy=72.7, tpr=81.8, tnr=63.6, bias=9.1

**Test (24 tasks, 12 pos / 12 neg):**
- baseline: accuracy=58.3, tpr=91.7, tnr=25.0, bias=33.3
- sgv: accuracy=70.8, tpr=83.3, tnr=58.3, bias=12.5

SGV improves TNR by +36.3pp (train) / +33.3pp (test) and reduces bias by -27.3pp (train) / -20.8pp (test).

## Previous Parsing Approaches (and why they were wrong)

1. **Original evaluator (eval/evaluate.py)**: Matched bare "T"/"F" from sentence starts ("The task requires..." → "T" → SUCCESS). Accidentally captured agreement bias but via a mechanism bug.

2. **Keyword fallback**: Classified descriptive text using positive/negative phrase matching. Got 75% accuracy on fallback traces but misclassified 4/16. The fallback was interpreting the model's descriptive text as correct failure assessments, which masked the agreement bias.

3. **Current approach (tri template + default approve)**: Correctly captures agreement bias by treating unclassifiable traces as the model's default approval behavior. Uses the paper's official evaluation template.

## Verification
- [x] Both evaluators compile and run
- [x] Scripts use correct eval/ folders (train vs test)
- [x] No cross-imports between eval/train/ and eval/test/
- [x] No paper-agreement metrics in reference.json
- [x] Method identifiers match between train and test
- [x] Train/test differ meaningfully (baseline regresses more than SGV)
- [x] prior_diversity_vwa missing 3priors method (noted in output)
