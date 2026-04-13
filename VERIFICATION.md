# Verification Report

## Initial Assessment

The workspace was not in a clean final-verification state when I started. The documented milestone had already been rolled back to `method_runs`, `action.yaml` was still set to `submit`, `scores.json` was empty, and the current synthetic dataset no longer matched the stale checkpoint result files. I also found method leakage in several files that should stay safe for from-scratch scientist agents, especially [`briefing/evaluation.md`](/home/user/briefing/evaluation.md) and [`scoring/DIRECTION.md`](/home/user/scoring/DIRECTION.md).

## Issues Found

- Critical: the packaged result artifacts were inconsistent. The current `data/synthetic_trajectories.json`, `checkpoints/results_*.json`, and `scoring/scores.json` did not describe the same run, so the workspace did not currently justify `core_claim`.
- Critical: method-side details leaked into problem-side guidance. `briefing/evaluation.md` and `scoring/DIRECTION.md` explicitly named and described the paper's method in a way that compromises from-scratch mode.
- Minor: `data/` metadata still referred to the paper method directly, which is avoidable leakage for scientists who should only see the problem setup.
- Minor: the existing checkpoint JSONs were stale and would have made `scripts/evaluate.sh --compare` evaluate the wrong thing against the current dataset.

## Fixes Applied

- Rewrote [`briefing/evaluation.md`](/home/user/briefing/evaluation.md) to describe the evaluation protocol and anchor numbers without naming or explaining the paper's specific method.
- Rewrote [`scoring/DIRECTION.md`](/home/user/scoring/DIRECTION.md), and tightened [`scoring/TARGETS.md`](/home/user/scoring/TARGETS.md) and [`scoring/CONSTRAINTS.md`](/home/user/scoring/CONSTRAINTS.md), so they constrain scientists to the correct problem family without leaking the exact paper algorithm.
- Made [`eval/evaluate.py`](/home/user/eval/evaluate.py), [`scripts/evaluate.sh`](/home/user/scripts/evaluate.sh), and [`data/generate_trajectories.py`](/home/user/data/generate_trajectories.py) more method-agnostic in their public-facing descriptions.
- Regenerated [`data/synthetic_trajectories.json`](/home/user/data/synthetic_trajectories.json) after cleaning its metadata.
- Deleted stale checkpoint outputs that no longer matched the current dataset, so the workspace now fails honestly instead of presenting inconsistent packaged evidence.
- After the latest completed rerun still underperformed, patched [`method/verifier.py`](/home/user/method/verifier.py) to state explicit completion-evidence rules for common web-task end actions and patched [`scripts/run.sh`](/home/user/scripts/run.sh) to invalidate checkpoints when either the dataset or verifier code changes.
- Ran one final forced recomputation under the new verifier signature and confirmed that the patched SGV verifier still underperforms the no-SGV baseline on the repaired substitute benchmark.

## Final Judgment

This workspace is not a `core_claim` reproduction, but it is now internally consistent and honestly packaged as `method_runs`. The repaired benchmark has been re-evaluated end-to-end multiple times on the faithful two-step SGV code path, including one final forced rerun after the completion-evidence patch, and SGV still underperforms the baseline on both overall accuracy and failure detection. The environment is therefore usable as a partial gym with honest negative evidence, clean problem/method separation, and reusable evaluation, but not as a successful confirmation of the paper's central result.

- Milestone: method_runs
- Ready for gym use: partial
- Confidence: high
- Key limitation: the available substitute model-plus-benchmark setting does not reproduce the paper's core SGV advantage
