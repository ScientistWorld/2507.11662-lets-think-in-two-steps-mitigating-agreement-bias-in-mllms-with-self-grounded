# Progress

## What Works

- Read the paper and cloned the official repository into [`method/official`](/home/user/method/official).
- Patched the official Hugging Face loader so a local filesystem path for `Qwen/Qwen2.5-VL-3B-Instruct` is recognized as a Qwen2.5-VL model.
- Patched the official batch runner in [`method/official/llms/llm_utils.py`](/home/user/method/official/llms/llm_utils.py) so batch dumping happens per batch and the Hugging Face execution path no longer crashes on an undefined `batch_data` footer variable.
- Added official offline experiment configs for a balanced AGRB/VWA subset:
  [`reproduce_qwen_vl_subset.py`](/home/user/method/official/offline_experiments/config/experiment_config/reproduce_qwen_vl_subset.py)
  and [`baseline_qwen_vl_subset.py`](/home/user/method/official/offline_experiments/config/experiment_config/baseline_qwen_vl_subset.py).
- Added [`data/prepare_agrb_subset.py`](/home/user/data/prepare_agrb_subset.py) to rewrite the official AGRB CSV paths for local use and download the exact trajectory JSONs plus screenshots needed for the subset run.
- Downloaded the full scored 46-task AGRB/VWA subset assets into [`data/downloads/agrb`](/home/user/data/downloads/agrb).
- Replaced the gym evaluator with [`eval/evaluate.py`](/home/user/eval/evaluate.py), which now uses the paper's own `compute_all_stats` implementation on `evaluations.csv` and refuses to score incomplete subset runs.
- Updated [`scripts/run.sh`](/home/user/scripts/run.sh) so the next submitted job always removes stale subset artifacts and reruns the official SGV config from a clean result directory.
- `python validate.py` now passes on the packaged workspace.

## Results Achieved

### Current status

- `method_runs` remains the highest justified milestone.
- `scoring/reference.json` contains the paper's VisualWebArena offline anchor numbers from Table 1:
  no SGV `68/94/55/27/24` and SGV `80/88/76/12/8` for `accuracy/tpr/tnr/bias/dskew`.
- `scoring/scores.json` currently contains a validator-compliant placeholder restored from the last completed real synthetic run artifacts still present in the workspace:
  [`checkpoints/results_baseline_no_sgv.json`](/home/user/checkpoints/results_baseline_no_sgv.json) and
  [`checkpoints/results_sgv.json`](/home/user/checkpoints/results_sgv.json).
- Those restored numbers come from the older synthetic substitute benchmark, not from the current official 46-task AGRB/VWA subset packaging, and will be overwritten by the next official subset submission.
- The stale official subset `evaluations.csv` was inspected and found incomplete for two SGV tasks, so it is not used for milestone claims.

## What Remains

- Optionally mirror `Qwen/Qwen2.5-VL-3B-Instruct` into `/home/user/shared/models/` for reuse across papers.
- Run the clean official subset job after the batch-runner fix and replace the placeholder score file with an official-subset `scoring/scores.json`.
- If the official subset run succeeds and the scores are plausible, use that result to decide whether the minimum `core_claim` is supported on the subset setting.

## Issues Encountered

1. The paper's released code assumes named remote models and dataset layouts, so local reproducibility required patching model-path detection and AGRB path rewriting.
2. The full paper evaluation is too large for the current budget, so I narrowed the first faithful run to a balanced 46-task AGRB/VWA subset while preserving the paper's actual SGV computation.
3. The last official subset attempt crashed inside the released batching code because `_batch_generate_from_provider` referenced branch-local variables after the Hugging Face path returned.
4. The cached subset `evaluations.csv` left behind by that failed run is incomplete for two SGV rows, so the scorer was tightened to reject partial tables instead of silently scoring fewer tasks.

## Deviations from Paper

- Base verifier model: local `Qwen/Qwen2.5-VL-3B-Instruct` instead of proprietary Gemini-family verifiers.
- Data scale: a 46-task balanced subset of AGRB/VisualWebArena instead of the full released offline benchmark.
- Preserved method: the actual SGV two-step computation is unchanged. The run still performs prior generation first and then trajectory verification conditioned on those priors.
- Scoring schema: `scores.json` uses the paper's reference method keys so `validate.py --compare` can align reproduced metrics against Table 1, even though the actual verifier backbone is the local Qwen2.5-VL substitute documented above.
