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

## Final Judgment

This workspace is still not ready to be finalized as `core_claim`. The repaired benchmark has now been re-evaluated end-to-end twice on the faithful two-step SGV code path, and the latest completed run shows a mixed result: SGV improved failure detection but still reduced success detection and overall accuracy. The remaining issues are now concentrated in benchmark/task semantics rather than packaging or structural correctness, and I have already patched the most concrete ambiguity for the next rerun.

- Milestone: method_runs
- Ready for gym use: partial
- Confidence: medium
- Key limitation: the current substitute benchmark still needs one more validated rerun after clarifying shopping-task completion with explicit purchase actions
